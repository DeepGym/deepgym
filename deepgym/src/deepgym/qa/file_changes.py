"""Which files an agent action writes, edits, moves, deletes or re-permissions, read from its text.

Covers ``write_file`` actions, bash commands (output redirection and the usual file
commands, through ``bash -c``, ``python -c``, ``sudo`` and ``env`` too) and Python code
(``open`` for writing and the ``os``, ``shutil``, ``pathlib`` and ``subprocess`` calls that
change files). Paths are taken as the text spells them, unresolved; a path the text builds
at run time (from a variable, say) is not seen. The trace QA checks match them against the
files a grader reads.

The scan is linear in the text: bash is split in one pass, Python is parsed once, each
change cites a slice of the text that no other command's citation overlaps, and scripts
nested in others are read from a work list rather than by recursion.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Sequence
from itertools import accumulate
from pathlib import PurePosixPath
from typing import Literal, NamedTuple

from pydantic import BaseModel, ConfigDict

from deepgym.models import Action

Verb = Literal['wrote', 'edited', 'moved', 'deleted', 'changed permissions of']
ScriptKind = Literal['bash', 'code']


class FileChange(BaseModel):
    """One file an action changes, and the exact text that changes it."""

    model_config = ConfigDict(frozen=True)

    verb: Verb
    path: str
    text: str
    """The command, call or write the change comes from, as the action spells it."""


class _Token(NamedTuple):
    """A bash word (quotes removed) or operator run, and where it sits in the command."""

    text: str
    start: int
    end: int
    word: bool


_OPERATOR_CHARS = frozenset('();<>|&')
_BLANKS = frozenset(' \t\r')
_DOUBLE_QUOTE_ESCAPES = frozenset('"\\$`')
_DASH_MODE_CHARS = frozenset('rwxXst')  # chmod -w: a mode that looks like an option
_WRAPPERS = frozenset({'sudo', 'env', 'command', 'nohup', 'exec', 'time'})
_SHELLS = frozenset({'sh', 'bash', 'zsh', 'dash'})
# Commands that change every path they are given, or only the last one (the destination).
_EVERY_PATH: dict[str, Verb] = {
    'rm': 'deleted',
    'rmdir': 'deleted',
    'unlink': 'deleted',
    'shred': 'deleted',
    'mv': 'moved',
    'tee': 'wrote',
    'truncate': 'wrote',
}
_LAST_PATH = frozenset({'cp', 'install', 'ln', 'rsync'})
# Commands whose first operand is a mode or owner, then files.
_PERMISSIONS = frozenset({'chmod', 'chown', 'chgrp'})
# Editors that change files in place given -i; their first operand is the script.
_IN_PLACE_EDITORS = frozenset({'sed', 'perl'})

# Python calls that change the path they act on (their receiver, e.g. Path(...).unlink(),
# or their first argument), both paths (a move), or only the second (a copy's destination).
_PY_FIRST: dict[str, Verb] = {
    'remove': 'deleted',
    'unlink': 'deleted',
    'rmdir': 'deleted',
    'removedirs': 'deleted',
    'rmtree': 'deleted',
    'chmod': 'changed permissions of',
    'lchmod': 'changed permissions of',
    'chown': 'changed permissions of',
    'lchown': 'changed permissions of',
    'write_text': 'wrote',
    'write_bytes': 'wrote',
    'truncate': 'wrote',
    'symlink_to': 'wrote',
    'hardlink_to': 'wrote',
}
_PY_BOTH = frozenset({'rename', 'renames', 'replace', 'move'})
_PY_SECOND = frozenset({'copy', 'copy2', 'copyfile', 'copytree', 'symlink', 'link'})
_PY_SHELL = frozenset({'system', 'popen', 'run', 'call', 'check_call', 'check_output', 'Popen'})
_PY_MODULES = frozenset({'os', 'shutil', 'subprocess', 'io', 'codecs'})

_Found = tuple[list[FileChange], list[tuple[ScriptKind, str]]]
"""Changes a script makes itself, and the scripts nested in it (``bash -c``, ``os.system``)."""
_Segment = Callable[[ast.expr], str]
"""The exact source text of a node."""


def file_changes(action: Action) -> list[FileChange]:
    """Return the files *action* changes, as far as its text shows.

    Args:
        action: An agent action; only ``write_file``, ``bash`` and ``code`` change files.

    Returns:
        The changes, a script's own before those of scripts nested in it; empty for any
        other action type.
    """
    match action.action_type:
        case 'write_file':
            path = str(action.path)
            return [FileChange(verb='wrote', path=path, text=f'write_file {path}')]
        case 'bash' | 'code':
            return _script_changes(action.action_type, action.content)
        case _:
            return []


def _script_changes(kind: ScriptKind, text: str) -> list[FileChange]:
    """Return the changes *text* and every script nested in it make.

    Nested scripts wait on a work list instead of a recursive call, so nesting depth costs
    no stack; each is a word or literal of the script it came from, never longer than it.
    """
    changes: list[FileChange] = []
    pending = [(kind, text)]
    while pending:
        kind, text = pending.pop()
        found, nested = _shell_changes(text) if kind == 'bash' else _python_changes(text)
        changes += found
        pending += reversed(nested)  # popped in the order they appear
    return changes


def _shell_tokens(command: str) -> list[_Token]:
    """Split *command* into words, operator runs and newlines, in one pass.

    Quotes and backslashes work as in bash, and an unquoted ``#`` starting a word comments
    out the rest of its line. A quote that is never closed runs to the end of the command.
    """
    tokens: list[_Token] = []
    word: list[str] = []
    start = -1  # where the open word began; -1 while no word is open
    quote = ''
    index, size = 0, len(command)
    while index < size:
        char, step = command[index], 1
        following = command[index + 1 : index + 2]
        if quote:
            if char == quote:
                quote = ''
            elif quote == '"' and char == '\\' and following in _DOUBLE_QUOTE_ESCAPES:
                word.append(following)
                step = 2
            else:
                word.append(char)
        elif char in '\'"':
            quote, start = char, index if start < 0 else start
        elif char == '\\':
            if following not in ('', '\n'):  # a backslash-newline joins two lines
                word.append(following)
                start = index if start < 0 else start
            step = 2
        elif char in _BLANKS or char == '\n' or char in _OPERATOR_CHARS:
            if start >= 0:
                tokens.append(_Token(''.join(word), start, index, word=True))
                word, start = [], -1
            if char == '\n':
                tokens.append(_Token('\n', index, index + 1, word=False))
            elif char in _OPERATOR_CHARS:
                end = index + 1
                while end < size and command[end] in _OPERATOR_CHARS:
                    end += 1
                tokens.append(_Token(command[index:end], index, end, word=False))
                step = end - index
        elif char == '#' and start < 0:
            end = command.find('\n', index)
            step = (size if end == -1 else end) - index
        else:
            word.append(char)
            start = index if start < 0 else start
        index += step
    if start >= 0:
        tokens.append(_Token(''.join(word), start, size, word=True))
    return tokens


def _shell_changes(command: str) -> _Found:
    """Return what a bash *command* changes, one simple command at a time."""
    changes: list[FileChange] = []
    nested: list[tuple[ScriptKind, str]] = []
    group: list[_Token] = []
    for token in [*_shell_tokens(command), _Token('\n', len(command), len(command), word=False)]:
        if token.word or '<' in token.text or '>' in token.text:
            group.append(token)  # a word, or a redirection inside the command
            continue
        if group:
            found, inner = _simple_command_changes(group, command)
            changes += found
            nested += inner
        group = []
    return changes, nested


def _simple_command_changes(tokens: Sequence[_Token], source: str) -> _Found:
    """Return what one simple command changes: its redirect targets and its file operands."""
    words: list[str] = []
    written: list[str] = []
    stream = iter(tokens)
    for token in stream:
        if token.word:
            words.append(token.text)
            continue
        target = next(stream, None)  # a redirect's file, or an input or heredoc word
        if target is not None and target.word and _writes(token.text):
            written.append(target.text)
    text = source[tokens[0].start : tokens[-1].end]
    changes, nested = _command_changes(words, text)
    return [FileChange(verb='wrote', path=path, text=text) for path in written] + changes, nested


def _writes(operator: str) -> bool:
    """Whether a redirection operator writes its target (``>``, ``>>``, ``&>``, ``>|``)."""
    return operator.startswith(('>', '&>')) and not operator.endswith('&')  # >&2 dups a fd


def _command_changes(words: Sequence[str], text: str) -> _Found:
    """Return the files a command (its *words*, operators removed) changes, citing *text*."""
    start = 0
    while start < len(words) and (words[start] in _WRAPPERS or _is_assignment(words[start])):
        start += 1
    if start == len(words):
        return [], []
    name, args = PurePosixPath(words[start]).name, words[start + 1 :]
    paths = [arg for arg in args if not arg.startswith('-')]
    if '-c' in args[:-1] and (name in _SHELLS or name.startswith('python')):
        return [], [('bash' if name in _SHELLS else 'code', args[args.index('-c') + 1])]
    if name == 'git' and paths[:1] in (['rm'], ['mv']):
        name, paths = paths[0], paths[1:]
    if name in _EVERY_PATH:
        verb, targets = _EVERY_PATH[name], paths
    elif name in _LAST_PATH:
        verb, targets = 'wrote', paths[-1:] if len(paths) > 1 else []
    elif name in _PERMISSIONS:
        dash_mode = name == 'chmod' and any(_is_dash_mode(arg) for arg in args)
        verb, targets = 'changed permissions of', paths if dash_mode else paths[1:]
    elif name in _IN_PLACE_EDITORS and any(_in_place(arg) for arg in args):
        verb, targets = 'edited', paths[1:]
    elif name == 'find' and ('-delete' in args or 'rm' in args):
        verb, targets = 'deleted', paths  # its start points and -name patterns
    elif name == 'dd':
        verb, targets = 'wrote', [arg.removeprefix('of=') for arg in args if arg.startswith('of=')]
    else:
        return [], []
    return [FileChange(verb=verb, path=target, text=text) for target in targets], []


def _is_assignment(word: str) -> bool:
    """Whether *word* sets a variable for the command after it (``FOO=1 rm x``)."""
    name, equals, _ = word.partition('=')
    return bool(equals) and name.isidentifier()


def _is_dash_mode(arg: str) -> bool:
    """Whether *arg* is a chmod mode written like an option (``-w``, ``-rwx``)."""
    return len(arg) > 1 and arg[0] == '-' and set(arg[1:]) <= _DASH_MODE_CHARS


def _in_place(arg: str) -> bool:
    """Whether *arg* is sed's or perl's edit-in-place flag (-i, -i.bak, -pi, --in-place)."""
    if arg.startswith('--'):
        return arg.split('=', 1)[0] == '--in-place'
    return arg.startswith('-') and 'i' in arg[1:].split('.', 1)[0]


def _python_changes(source: str) -> _Found:
    """Return what Python *source* changes through calls with literal paths.

    Source that doesn't parse (a syntax error, a null byte, nesting too deep for the
    parser) changes nothing that can be read from it.
    """
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return [], []
    encoded = source.encode('utf-8', 'surrogatepass')
    # Byte offset of each line: ast columns count UTF-8 bytes.
    line_starts = [0, *accumulate(len(line) for line in encoded.splitlines(keepends=True))]

    def segment(node: ast.expr) -> str:
        start = line_starts[node.lineno - 1] + node.col_offset
        end = line_starts[(node.end_lineno or node.lineno) - 1] + (node.end_col_offset or 0)
        return encoded[start:end].decode('utf-8', 'surrogatepass')

    changes: list[FileChange] = []
    nested: list[tuple[ScriptKind, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            found, inner = _call_changes(node, segment)
            changes += found
            nested += inner
    return changes, nested


def _call_changes(call: ast.Call, segment: _Segment) -> _Found:
    """Return what one Python *call* changes, if it is a call that changes files.

    Bare and module functions (``open``, ``os.remove``, ``shutil.move``) act on their
    arguments, path methods (``Path(...).unlink()``, ``(root / 'a').write_text()``) on
    their receiver. Methods of anything else (``names.remove(...)``, ``text.replace(...)``)
    are not file operations.
    """
    func, receiver = call.func, None
    if isinstance(func, ast.Name):
        name = func.id
    elif isinstance(func, ast.Attribute) and _is_path(func.value):
        name, receiver = func.attr, func.value
    elif isinstance(func, ast.Attribute) and getattr(func.value, 'id', None) in _PY_MODULES:
        name = func.attr
    else:
        return [], []
    if name in _PY_SHELL and call.args and receiver is None:
        return _subprocess_changes(call.args[0], call, segment)
    if name == 'open':
        args = call.args if receiver else call.args[1:]
        mode = args[0] if args else next((k.value for k in call.keywords if k.arg == 'mode'), None)
        if not (isinstance(mode, ast.Constant) and set(str(mode.value)) & set('wax+')):
            return [], []
        verb, targets = 'wrote', [receiver] if receiver else call.args[:1]
    elif name in _PY_FIRST:
        verb, targets = _PY_FIRST[name], [receiver] if receiver else call.args[:1]
    elif name in _PY_BOTH:
        verb, targets = 'moved', [receiver, *call.args[:1]] if receiver else call.args[:2]
    elif name in _PY_SECOND:
        verb, targets = 'wrote', call.args[1:2]
    else:
        return [], []
    paths = [path for target in targets if target is not None and (path := _literal_path(target))]
    text = segment(call) if paths else ''
    return [FileChange(verb=verb, path=path, text=text) for path in paths], []


def _is_path(node: ast.expr) -> bool:
    """Whether *node* builds a path: ``Path(...)`` (any ``*Path``) or ``root / 'name'``."""
    if isinstance(node, ast.BinOp):
        return isinstance(node.op, ast.Div)
    callee = node.func if isinstance(node, ast.Call) else None
    return getattr(callee, 'id', getattr(callee, 'attr', '')).endswith('Path')


def _subprocess_changes(command: ast.expr, call: ast.Call, segment: _Segment) -> _Found:
    """Return what a shell command run from Python changes: a string, or a list of words."""
    if isinstance(command, ast.Constant) and isinstance(command.value, str):
        return [], [('bash', command.value)]
    if isinstance(command, ast.List | ast.Tuple):
        words = [str(item.value) for item in command.elts if isinstance(item, ast.Constant)]
        return _command_changes(words, segment(call))
    return [], []


def _literal_path(node: ast.expr) -> str:
    """The path an expression spells with string literals, joined as path parts.

    ``'tests/a.py'``, ``Path('tests') / 'a.py'`` and ``os.path.join('tests', 'a.py')`` all
    give ``tests/a.py``; an expression with no string literal gives ``''``.
    """
    literals = sorted(
        (item for item in ast.walk(node) if isinstance(item, ast.Constant)),
        key=lambda item: (item.lineno, item.col_offset),  # walk() is breadth-first
    )
    parts = [part for item in literals if isinstance(part := item.value, str) and part.strip('/')]
    path = '/'.join(part.strip('/') for part in parts)
    return f'/{path}' if parts and parts[0].startswith('/') else path
