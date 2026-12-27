"""Let an AI that has not seen the verifier write answers to a gym, right ones and wrong ones.

One headless session of the host's Claude Code gets what a solver has, the code under ``repo/`` and
the fix, in a folder of its own that goes away with it. It is locked as the agent of a build is, and
more tightly: no network, no ``deepgym`` package, and nothing else of the gym. What it writes, QA
grades as it does any answer from outside (see :mod:`deepgym.qa.answers`).
"""

from __future__ import annotations

import ast
import contextlib
import json
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from pydantic import JsonValue

from deepgym.case_text import written_out
from deepgym.exceptions import ProviderUnavailableError
from deepgym.factory.build_store import session_events
from deepgym.factory.builder_credentials import (
    HostCredential,
    authoring_env,
    signed_in,
    trace_scrubber,
)
from deepgym.factory.builder_gate import copy_file, open_directory
from deepgym.factory.builder_process import run_cli
from deepgym.factory.builder_reads import mounted, readable_paths, unreadable_paths
from deepgym.factory.builder_sandbox import closed_claude_args
from deepgym.factory.builder_session import own_error
from deepgym.factory.builder_start import check_claude_sandbox
from deepgym.factory.builder_temp import claude_temp
from deepgym.factory.host_cli import host_cli
from deepgym.factory.second_ai_probe import check_blind
from deepgym.file_writing import write_atomically
from deepgym.json_reading import read_json
from deepgym.json_redaction import redact_json
from deepgym.judge import deepgym_packages
from deepgym.models import Environment
from deepgym.qa.answer_files import WORDS
from deepgym.qa.evidence import printable
from deepgym.registry import support_file_paths
from deepgym.solution_runtime import apply_patch

_PROMPT = Path(__file__).with_name('second_ai.md')
RECORD = 'session.jsonl'
"""The file that keeps what the session did, beside its answers."""
SAID = 'said.txt'
"""The file with its last words, for a person: what it did not try, and what in the task and the fix
does not fit."""
_CHECK = 'Checking that Claude Code cannot get at the verifier here.'
_START = (
    'Claude Code writes now, which takes ten minutes to an hour. What it does, as it goes: {record}'
)


@dataclass(frozen=True)
class BlindSession:
    """A session of Claude Code that is held to one folder."""

    binary: str
    credential: HostCredential
    workspace: Path
    home: Path

    @contextlib.contextmanager
    def locked(self, credential: HostCredential) -> Iterator[tuple[list[str], dict[str, str]]]:
        """The arguments and the environment that it starts with, signed in with *credential*."""
        env = authoring_env('claude', self.workspace, self.home, credential.env, self.binary)
        del env['DEEPGYM_QA_DIR']
        (self.home.parent / 'bin' / 'deepgym').unlink(missing_ok=True)
        source = str(self.workspace)
        readable = readable_paths(self.workspace, self.home, source, None, self.binary, env)
        # DeepGym's package can hold the fix of a gym made from DeepGym, and says how gyms grade.
        closed = [*unreadable_paths(self.home, self.binary), *map(Path, deepgym_packages())]
        with claude_temp() as temp:
            env['CLAUDE_CODE_TMPDIR'] = str(temp)
            args = closed_claude_args(self.workspace, self.home, (*mounted(readable), temp), closed)
            yield [self.binary, *args, '--effort', 'max'], env


class Written(NamedTuple):
    """What a session has left."""

    answers: Path
    """The folder with its answers."""
    after: list[str]
    """What to say of it once QA has graded them."""


def write_answers(gym: Path, env: Environment, place: Path, say: Callable[[str], None]) -> Written:
    """Let Claude Code write answers to *env*, the patch gym in the folder *gym*. Once it starts,
    the new folder *place* gets what it does (:data:`RECORD`), and at the end its last words
    (:data:`SAID`) and its answers. What to tell a person meanwhile goes to *say*.

    Raises:
        NotReadyError: If it cannot start here, or could read the verifier.
        ValueError: If the fix is not one of the code under ``repo/``.
        ProviderUnavailableError: If it wrote no answer.
    """
    binary, credential = host_cli('claude', str(gym))
    if sys.platform == 'linux':
        check_claude_sandbox()
    # A command that it left running can still write there, which must not cost the answers.
    aside = tempfile.TemporaryDirectory(prefix='deepgym-second-ai-', ignore_cleanup_errors=True)
    with aside as root:
        workspace, home = Path(root, 'work').resolve(), Path(root, 'home').resolve()
        home.mkdir()
        own = _give(gym, env, workspace)
        session = BlindSession(binary, credential, workspace, home)
        say(_CHECK)
        check_blind(session, gym)
        say(_START.format(record=place / RECORD))
        named = ', '.join(f'repo/{name}' for name in own)
        if named:
            say(
                f'The verifier itself uses this, and the second AI can read it: {named}. If it '
                'shows how answers are graded, keep it beside repo/.'
            )
        place.mkdir(parents=True)
        model, error = _run(session, place / RECORD, say)
        answers = place / 'claude'
        if left := _take(workspace / 'answers', answers):
            say(f'Not taken, as it is no plain file: {", ".join(left)}')
    names = sorted(path.stem for path in answers.glob('*.diff'))
    why = f'{error} {credential.renew}'.strip() if error else 'It gave no reason.'
    if not names:
        raise ProviderUnavailableError(f'The second AI ended without an answer. {why}')
    if error:
        say(f'The second AI ended early, so some of its answers can be missing. {why}')
    _sign(answers / WORDS, names, model)
    after = []
    if named:
        after.append(
            f'It could read {named}, so it knew part of the grader. If that shows how answers are '
            'graded, move it beside repo/ before you ask again.'
        )
    if (said := place / SAID).is_file():
        words = said.read_text(encoding='utf-8').splitlines()
        quoted = '\n'.join(f'> {line}'.rstrip() for line in words)
        first = 'Read first what the second AI says of its answers and of the gym'
        after.append(f'\n{first} ({said}):\n\n{quoted}\n')
    return Written(answers, after)


def _give(gym: Path, env: Environment, workspace: Path) -> list[str]:
    """Write what the session gets into the new folder *workspace*. The files have the names that a
    patch uses. Return those that the verifier uses itself (:func:`_verifiers_own`)."""
    metadata = read_json((gym / 'metadata.json').read_text(encoding='utf-8'))
    places = dict(support_file_paths(gym, metadata.get('support_files', [])))
    before = {
        name: text
        for name, text in env.patch_files.items()
        if Path(places.get(name, 'repo')).parts[:1] == ('repo',)
    }
    fix = env.reference_solution or ''
    try:
        after = apply_patch(fix, before)
    except ValueError as exc:
        raise ValueError(
            f'A second AI gets the files under repo/ and no other, and the fix of {env.name} needs '
            f'more than these: {exc}'
        ) from exc
    files = {'TASK.md': env.task, 'fix.diff': fix}
    files |= {f'before/{name}': text for name, text in before.items()}
    files |= {f'after/{name}': text for name, text in after.items()}
    for name, text in files.items():
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8', newline='')
    (workspace / 'answers').mkdir()
    helpers = [text for name, text in env.support_files.items() if name not in before]
    untouched = {name: text for name, text in before.items() if after.get(name) == text}
    return _verifiers_own(before, untouched, env.task, '\n'.join([env.verifier_source, *helpers]))


def _verifiers_own(
    code: Mapping[str, str], untouched: Mapping[str, str], task: str, judge: str
) -> list[str]:
    """The Python files under repo/ that rather belong to the verifier, such as a driver. The
    *judge* names each, no other file of the *code* imports it, the fix leaves it *untouched*, and
    the *task* does not show it."""
    imported = {name.rpartition('.')[2] for text in code.values() for name in _imports(text)}
    return [
        name
        for name, text in untouched.items()
        if (file := PurePosixPath(name)).suffix == '.py'
        and file.name in judge
        and file.stem not in {*imported, '__init__'}
        and text not in task
    ]


def _imports(source: str) -> Iterator[str]:
    """The names that *source* imports, if it is Python."""
    try:
        nodes = list(ast.walk(ast.parse(source)))
    except (SyntaxError, ValueError):
        return
    for node in nodes:
        if isinstance(node, ast.Import | ast.ImportFrom):
            yield from (alias.name for alias in node.names)
        if isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


def _run(session: BlindSession, record: Path, say: Callable[[str], None]) -> tuple[str, str]:
    """Run the session, and keep what it does in *record*, without the login: each event as it
    comes, and all of them at the end. Its last words go into :data:`SAID`. Return its model, and
    why it ended if that was an error."""
    scrub = trace_scrubber(str(session.workspace), session.credential)
    with (
        session.locked(session.credential) as (argv, env),
        record.open('w', encoding='utf-8') as kept,
    ):

        def on_line(line: str) -> None:
            # On the thread that drains the CLI's output. If it ended here, the CLI would block.
            with contextlib.suppress(OSError):
                kept.write(scrub([line])[0])
                kept.flush()
                if model := _model(session_events(line)):
                    say(f'Model: {model}, the default for your login or key.')

        result = run_cli(
            [*argv, '--', _PROMPT.read_text(encoding='utf-8')],
            session.workspace,
            env,
            headless=True,
            on_line=on_line,
            while_running=signed_in(session.home, session.credential),
        )
    events = redact_json(session_events(result.stdout), scrub)
    write_atomically(record, ''.join(f'{json.dumps(event)}\n' for event in events))
    ended = f'It exited with code {result.returncode}.' if result.returncode else ''
    error = printable(own_error(events)) or ended
    if last := '' if error else _last_words(events):
        record.with_name(SAID).write_text(f'{last}\n', encoding='utf-8')
    return _model(events), error


def _model(events: Sequence[Mapping[str, JsonValue]]) -> str:
    """The name of the model, which Claude Code's first event has, or nothing."""
    named = (event.get('model') for event in events if event.get('subtype') == 'init')
    return next((printable(name) for name in named if isinstance(name, str)), '')


def _last_words(events: Sequence[Mapping[str, JsonValue]]) -> str:
    last = [event.get('result') for event in events if event.get('type') == 'result']
    return printable(str(last[-1] or '').expandtabs(4)) if last else ''


def _take(answers: Path, out: Path) -> list[str]:
    """Copy each file in *answers*, which the session wrote, into the new folder *out*, and follow
    no link. Return the names of what is no plain file, or has a name that no terminal shows. A
    hidden one is no answer: Claude Code makes a folder .claude where it works."""
    out.mkdir()
    left = []
    with open_directory(answers) as folder:
        for path in sorted(p for p in answers.iterdir() if not p.name.startswith('.')):
            try:
                if not path.name.isprintable():
                    raise ValueError
                copy_file(folder, path.name, out / path.name)
            except (OSError, ValueError):
                left.append(written_out(path.name))
    return left


def _sign(words: Path, names: list[str], model: str) -> None:
    """Say in *words* which *model* wrote each of the answers *names*. What it says of them stays,
    as text that UTF-8 can hold, unless it is no JSON object of objects."""
    try:
        held = read_json(words.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        held = {}
    said = held if isinstance(held, dict) else {}
    signed = {}
    for name in names:
        told = said[name] if isinstance(said.get(name), dict) else {}
        texts = {k: v if isinstance(v, str) else json.dumps(v) for k, v in told.items()}
        fit = {k: v.encode('utf-8', 'backslashreplace').decode() for k, v in texts.items()}
        signed[name] = fit | {'by': model}
    words.write_text(json.dumps(signed, indent=2) + '\n', encoding='utf-8')
