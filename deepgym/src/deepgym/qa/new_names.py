"""Names and keys that only the fixed code has. When a case asks the unfixed code for one, the error
is no bug of the code. The case tests how the fix is written, and a right fix that is written
another way would fail it too, unless the task says the name. An error is taken for such a question
only where it says so for sure. Any other counts as a crash of the code's own."""

from __future__ import annotations

import ast
import builtins
import contextlib
import re
from collections.abc import Collection, Iterator, Mapping
from pathlib import PurePosixPath

from deepgym.adversarial import defined_names
from deepgym.models import Environment, MultiTurnEnvironment, RunResult
from deepgym.qa.episode_mutants import reference_writes
from deepgym.solution_runtime import apply_patch

Asked = tuple[str, str, str]
"""What a case can ask code for: ``module``, ``class``, ``function`` or ``key``, whose it is, and
the name of the thing itself."""

_UNEXPECTED = 'got an unexpected keyword argument'
_NOT_THERE = (
    # The runtime calls the module that the verifier loaded the solution.
    ('module', re.compile(r"\b(?P<owner>solution) has no attribute '(?P<name>\w+)'")),
    ('module', re.compile(r"module '(?:\w+\.)*(?P<owner>\w+)' has no attribute '(?P<name>\w+)'")),
    ('module', re.compile(r"import name '(?P<name>\w+)' from '(?:\w+\.)*(?P<owner>\w+)'")),
    ('class', re.compile(r"'(?P<owner>\w+)' (?:object )?has no attribute '(?P<name>\w+)'")),
    ('class', re.compile(rf"\b(?P<owner>\w+)\.__init__\(\) {_UNEXPECTED} '(?P<name>\w+)'")),
    ('function', re.compile(rf"\b(?P<owner>\w+)\(\) {_UNEXPECTED} '(?P<name>\w+)'")),
    ('key', re.compile(r"(?P<owner>KeyError): '(?P<name>[^'\n]+)'")),
)
"""The errors by which Python and the runtime say that something does not exist."""
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def unnamed_names(before: Mapping[str, str], after: Mapping[str, str], task: str) -> set[Asked]:
    """What the Python files changed from *before* to *after* the fix define only then, and *task*
    does not name. An unchanged file may be the verifier's own, so none is looked at."""
    new: set[Asked] = set()
    asked: set[tuple[str, str]] = set()  # what the unfixed code asks for itself
    shown: set[str] = set()
    for path, source in after.items():
        old = before.get(path, '')
        if path.endswith('.py') and source != old:
            new |= set(_defined(path, source)) - set(_defined(path, old))
            asked |= set(_asked(old))
            shown |= {line.strip() for line in old.splitlines()}
    # The unfixed code that a task shows names nothing new.
    said = _code('\n'.join(line for line in task.splitlines() if line.strip() not in shown))
    return {item for item in new if item[2] not in said and (item[0], item[2]) not in asked}


def _defined(path: str, source: str) -> Iterator[Asked]:
    """What the Python file *path* defines, as an error would name it."""
    file = PurePosixPath(path)
    module = file.parent.name if file.stem == '__init__' else file.stem
    for name in set(defined_names(source)).difference(dir(builtins)):
        yield 'module', module, name
        yield 'module', 'solution', name
    with contextlib.suppress(SyntaxError, ValueError, MemoryError, RecursionError):
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ClassDef):
                yield from (('class', node.name, name) for name in _members(node))
            elif isinstance(node, _FUNCTIONS):
                arguments = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
                yield from (('function', node.name, argument.arg) for argument in arguments)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                yield 'key', 'KeyError', node.value


def _asked(source: str) -> Iterator[tuple[str, str]]:
    """The attributes that Python *source* reads and the keywords that it passes."""
    with contextlib.suppress(SyntaxError, ValueError, MemoryError, RecursionError):
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                yield 'class', node.attr
            elif isinstance(node, ast.keyword) and node.arg:
                yield 'function', node.arg


def _members(cls: ast.ClassDef) -> Iterator[str]:
    """What *cls* gives its objects: methods, fields, and what a method sets on ``self``."""
    for statement in cls.body:
        if isinstance(statement, _FUNCTIONS):
            yield statement.name
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            yield from (target.id for target in targets if isinstance(target, ast.Name))
    for node in ast.walk(cls):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            if isinstance(node.value, ast.Name) and node.value.id == 'self':
                yield node.attr


def _code(task: str) -> set[str]:
    """What stands in *task* as code: in backticks or quotes, or as a call, an argument or an
    attribute. A word of a sentence names nothing."""
    spans = re.findall(r'`([^`\n]+)`', task)
    words = re.findall(r'\w+', ' '.join(spans))
    quoted = [text for pair in re.findall(r"""'([^'\n]+)'|"([^"\n]+)\"""", task) for text in pair]
    return {*spans, *words, *quoted, *re.findall(r'\b\w+\b(?=\(|\s*=)|(?<=\.)\w+', task)}


def names_of_the_fix(env: Environment | MultiTurnEnvironment) -> set[Asked]:
    """What only the reference of *env* defines and its task does not name. Nothing where the
    answer is neither a patch nor an episode, which have no unfixed files."""
    if isinstance(env, MultiTurnEnvironment):
        actions, (writes, _) = env.reference_actions or [], reference_writes(env)
        fixed = {path: actions[index].content for path, index in writes.items()}
        return unnamed_names(env.files, fixed, env.task)
    try:
        fixed = apply_patch(env.reference_solution or '', env.patch_files)
    except ValueError:
        return set()
    return unnamed_names(env.patch_files, fixed, env.task)


def asks_for(result: RunResult, names: Collection[Asked]) -> str | None:
    """Say which case of *result* ended because one of *names* is not there, if any did."""
    for case in result.cases or () if names else ():
        error = '' if case.passed else case.error or ''
        for kind, pattern in _NOT_THERE:
            for missing in pattern.finditer(error):
                name = missing['name']
                # The input brings a key. The name of a function or an option in it is the
                # verifier's own choice, which no answer gets to see.
                given = kind == 'key' and name in case.input_summary
                if (kind, missing['owner'], name) in names and not given:
                    return (
                        f'case {case.id!r} asks for `{missing["name"]}`, a name that only the '
                        'reference has. A right answer may use another: say the name in task.md, '
                        'in backticks, or test through what the code had before'
                    )
    return None
