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
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from subprocess import CompletedProcess

from deepgym.case_text import written_out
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
from deepgym.factory.builder_renewal import run_through_renewals
from deepgym.factory.builder_sandbox import closed_claude_args
from deepgym.factory.builder_start import check_claude_sandbox
from deepgym.factory.builder_temp import claude_temp
from deepgym.factory.builds_apart import other_builds
from deepgym.factory.host_cli import host_cli
from deepgym.factory.second_ai_end import (
    ANSWERS,
    RECORD,
    Written,
    hand_over,
    model_of,
    read_end,
)
from deepgym.factory.second_ai_probe import check_blind
from deepgym.file_writing import write_atomically
from deepgym.json_redaction import redact_json
from deepgym.judge import deepgym_packages
from deepgym.models import Environment
from deepgym.registry import verifiers_files
from deepgym.solution_runtime import apply_patch

_PROMPT = Path(__file__).with_name('second_ai.md')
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
    model: str = ''
    """Empty for the default of the login or key."""

    @contextlib.contextmanager
    def locked(self, credential: HostCredential) -> Iterator[tuple[list[str], dict[str, str]]]:
        """The arguments and the environment that it starts with, signed in with *credential*."""
        env = authoring_env('claude', self.workspace, self.home, credential.env, self.binary)
        del env['DEEPGYM_QA_DIR']
        (self.home.parent / 'bin' / 'deepgym').unlink(missing_ok=True)
        source = str(self.workspace)
        readable = readable_paths(self.workspace, self.home, source, None, self.binary, env)
        closed = [*unreadable_paths(self.home, self.binary), *other_builds(self.home, readable)]
        # DeepGym's package can hold the fix of a gym made from DeepGym, and says how gyms grade.
        closed += map(Path, deepgym_packages())
        with claude_temp() as temp:
            env['CLAUDE_CODE_TMPDIR'] = str(temp)
            args = closed_claude_args(self.workspace, self.home, (*mounted(readable), temp), closed)
            model = ['--model', self.model] if self.model else []
            yield [self.binary, *args, '--effort', 'max', *model], env


def write_answers(
    gym: Path, env: Environment, model: str, place: Path, say: Callable[[str], None]
) -> Written:
    """Let Claude Code write answers to *env*, the patch gym in the folder *gym*: with *model*, or
    the default of the login or key if that is empty. Once it starts, the new folder *place* gets
    what it does (:data:`RECORD`), and at the end its last words
    (:data:`~deepgym.factory.second_ai_end.SAID`) and its answers. What to tell a person meanwhile
    goes to *say*.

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
        session = BlindSession(binary, credential, workspace, home, model)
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
        served, error = _run(session, place / RECORD, say)
        if left := _take(workspace / 'answers', place / ANSWERS):
            say(f'Not taken, as it is no plain file: {", ".join(left)}')
    why = f'{error} {credential.renew}' if error else ''
    written = hand_over(place, '.diff', {'by': served}, why.strip(), say)
    if not named:
        return written
    knew = (
        f'It could read {named}, so it knew part of the grader. If that shows how answers are '
        'graded, move it beside repo/ before you ask again.'
    )
    return written._replace(after=[knew, *written.after])


def _give(gym: Path, env: Environment, workspace: Path) -> list[str]:
    """Write what the session gets into the new folder *workspace*. The files have the names that a
    patch uses. Return those that the verifier uses itself (:func:`_verifiers_own`)."""
    own = verifiers_files(gym)
    before = {name: text for name, text in env.patch_files.items() if name not in own}
    fix = env.reference_solution or ''
    try:
        after = apply_patch(fix, before)
    except ValueError as exc:
        raise ValueError(
            f'A second AI gets the files under repo/ and no other, and the fix of {env.name} needs '
            f'more than these: {exc}'
        ) from exc
    files = {'task.md': env.task, 'fix.diff': fix}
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
    comes, and all of them at the end. Its last words go beside it. Return its model, and why it
    ended if that was an error."""
    secrets, models = set(session.credential.secrets), set()
    scrub = trace_scrubber(str(session.workspace), secrets)
    with (
        session.locked(session.credential) as (argv, env),
        record.open('w', encoding='utf-8') as kept,
    ):

        def on_line(line: str) -> None:
            # On the thread that drains the CLI's output. If it ended here, the CLI would block.
            with contextlib.suppress(OSError):
                kept.write(scrub([line])[0])
                kept.flush()
                model = model_of(session_events(line))
                if model and model not in models:  # Each start of the session names it.
                    models.add(model)
                    usual = '' if session.model else ', the default for your login or key'
                    say(f'Model: {model}{usual}.')

        def run(said: str, *options: str) -> CompletedProcess[str]:
            return run_cli(
                [*argv, *options, '--', said],
                session.workspace,
                env,
                headless=True,
                on_line=on_line,
                while_running=signed_in(session.home, session.credential),
            )

        start = partial(run, _PROMPT.read_text(encoding='utf-8'))
        result = run_through_renewals(start, run, env, secrets, on_line, say)
    events = redact_json(session_events(result.stdout), scrub)
    write_atomically(record, ''.join(f'{json.dumps(event)}\n' for event in events))
    ended = f'It exited with code {result.returncode}.' if result.returncode else ''
    return read_end(events, ended, scrub, record.parent)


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
