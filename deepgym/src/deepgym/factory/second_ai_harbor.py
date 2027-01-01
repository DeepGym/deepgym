"""Let an AI that has not seen the tests of a Harbor task write answers to it, right ones and wrong
ones.

One headless session of Claude Code runs at E2B, on the machine that the task gives its agents, with
the instruction and the task's own solution beside it. The tests stay here, and before it starts the
machine is searched for a copy of them. The login stays here too: the host forwards each call.

What it writes are somebody else's scripts. They run at E2B alone, never on this machine.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import io
import json
import re
import shlex
import tarfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from string import Template
from typing import TYPE_CHECKING

from pydantic import JsonValue

from deepgym.agents.base import Budget
from deepgym.agents.cli import ClaudeCodeAgent
from deepgym.case_text import written_out
from deepgym.cli_host_login import claude_login
from deepgym.cli_runtime import CliExecution, CliRequest, EventObserver
from deepgym.exceptions import DeepGymError, SandboxError
from deepgym.factory.builder_start import NotReadyError
from deepgym.factory.second_ai_end import ANSWERS, RECORD, Written, hand_over, read_end
from deepgym.harbor.agent import DEFAULT_AGENT_TIMEOUT_S
from deepgym.harbor.environment import HarborEnvironment
from deepgym.harbor.images import agent_image
from deepgym.harbor.session import HarborSession
from deepgym.json_reading import read_json
from deepgym.own_claude_code import MOST_OUTPUT_TOKENS
from deepgym.qa.solution_signs import blob_id
from deepgym.redaction import redactor
from deepgym.sandboxes.uploads import upload_to
from deepgym.session import OUTPUT_DIR, _standalone
from deepgym.who_waits import when_free

if TYPE_CHECKING:
    from deepgym.core import DeepGym
    from deepgym.harbor.task import HarborTask

MODEL = 'claude-opus-5-6'
"""What ``--second-ai claude`` means at E2B, where a session has to name its model."""
_PROMPT = Path(__file__).with_name('second_ai_harbor.md')
_OUT = f'{OUTPUT_DIR}/answers'
_LONGEST_S = 20 * 3600
"""No session comes near it: the longest of ours took two hours, and E2B ends a machine after 24. A
session without a limit ends once this machine is silent for two minutes, as when it sleeps. One
with a limit waits for it."""
_SEARCH_S = 1800
_LEAST_MEMORY_MB = 4096
"""For the task and Claude Code together."""


class _Session(HarborSession):
    """The session of the second AI. What it does goes into *events_file* as it comes."""

    def __init__(self, dg: DeepGym, env: HarborEnvironment, events_file: Path) -> None:
        super().__init__(dg, env)
        self._events_file = events_file
        self.online = self._conditions.agent_network
        self.events: list[dict[str, JsonValue]] = []

    def give(self, files: Mapping[str, bytes]) -> None:
        """Write *files* by their paths there, for whichever user works on the machine."""
        upload_to(self._backend._sandbox, ((content, path) for path, content in files.items()))
        folders = sorted({f'/{PurePosixPath(path).parts[1]}' for path in files})
        self._as_root(f'chmod -R 755 {shlex.join(folders)}', 60)

    def copies(self, hidden: Mapping[str, bytes]) -> tuple[dict[str, str], list[str]]:
        """Which of the files *hidden* the machine holds too, by their content, and where. And the
        git repositories there that could not be read."""
        sizes = sorted({str(len(text)) for text in hidden.values()})
        search = _standalone('factory/second_ai_search.py', '/', *sizes)
        found = read_json(self._as_root(search, _SEARCH_S))
        where = {blob: f'the history in {written_out(path)}' for blob, path in found['blobs']}
        where |= {digest: written_out(path) for digest, path in found['files']}
        copies = {}
        for name, text in hidden.items():
            ids = (hashlib.sha256(text).hexdigest(), blob_id(text), blob_id(text, sha256=True))
            if held := [where[one] for one in ids if one in where]:
                copies[name] = held[0]
        return copies, [written_out(path) for path in found['unread']]

    def run_cli(self, request: CliRequest, on_event: EventObserver) -> CliExecution:
        self._events_file.parent.mkdir(parents=True)
        with self._events_file.open('w', encoding='utf-8') as kept:

            def seen(event: dict[str, JsonValue]) -> str | None:
                self.events.append(event)
                with contextlib.suppress(OSError):  # A full disk must not cost the session.
                    kept.write(json.dumps(event) + '\n')
                    kept.flush()
                return on_event(event)

            return super().run_cli(request, seen)

    def answers(self) -> dict[str, bytes]:
        """What it has left in its folder for answers, once it has stopped."""
        packed = self._backend.archive_workdir(artifacts=((_OUT, ()),))
        with tarfile.open(fileobj=io.BytesIO(packed), mode='r:gz') as archive:
            return {
                f'/{entry.name}'.removeprefix(f'{_OUT}/'): archive.extractfile(entry).read()
                for entry in archive
                if entry.isfile()
            }

    def _as_root(self, command: str, seconds: float) -> str:
        done = self._backend.exec_trusted(command, seconds)
        if done.exit_code:
            raise SandboxError(f'The machine of the second AI could not be made: {done.output}')
        return done.output


def write_answers(
    dg: DeepGym,
    env: HarborEnvironment,
    model: str,
    private: Sequence[Path],
    place: Path,
    say: Callable[[str], None],
) -> Written:
    """Let Claude Code with *model* write answers to the Harbor task *env*. Once it starts, the new
    folder *place* gets what it does, and at the end its last words and its answers. What to tell a
    person meanwhile goes to *say*.

    Neither the tests nor the files *private*, which can quote them, are given to its machine.

    Raises:
        NotReadyError: If the login here cannot serve a session at E2B, or the machine holds
            tests/test.sh or one of *private* all the same.
        ProviderUnavailableError: If it wrote no answer.
    """
    try:
        claude_login()
    except ValueError as exc:
        raise NotReadyError(str(exc)) from exc
    task = env.harbor_task
    given = {'/check/instruction.md': task.instruction.encode()}
    given |= {f'/solution/{name}': content for name, content in task.solution.items()}
    say('Its machine at E2B is being made. The first time, that can take ten minutes.')
    with when_free(_Session, dg, _without_tests(env, dg), place / RECORD) as session:
        initial = session.start()
        session.give(given)
        known = _look(session, task.tests, private, say)
        say(
            f'Claude Code writes now, with {model}, which takes ten minutes to two hours. What it '
            f'does, as it goes: {place / RECORD}'
        )
        agent = ClaudeCodeAgent(
            model=model, host_relay=True, anthropic_output_tokens=MOST_OUTPUT_TOKENS
        )
        prompt, budget = _prompt(task, session.online), Budget(max_seconds=_LONGEST_S)
        files, ended = {}, ''
        try:
            result = agent.run(session, initial, task=prompt, budget=budget)
            if result.termination_reason != 'completed':
                ended = result.error or f'It ended with {result.termination_reason}.'
            files = session.answers()
        except DeepGymError as exc:  # Its machine is gone, say. A reason of its own comes first.
            ended = str(exc)
    _keep(files, place / ANSWERS, say)
    served, error = read_end(session.events, ended, redactor(()), place)
    if error and not files:
        error = (
            f'{error.rstrip(".")}. If your login or key cannot use {model}, give --second-ai the '
            'full name of another model.'
        )
    sign = {'by': served or model, 'only_at': 'e2b'}
    written = hand_over(place, '.sh', sign, error, say)
    return written._replace(after=[*known, *written.after])


def _without_tests(env: HarborEnvironment, dg: DeepGym) -> HarborEnvironment:
    """*env* for the session, on the image of its agents, which QA has built already: of the tests
    it has the names only, no time limit of the task's, and memory for Claude Code too."""
    built = agent_image(env, dg)
    task = built.harbor_task
    memory = max(task.resources.memory_mb or 0, _LEAST_MEMORY_MB)
    blind = task.model_copy(
        update={
            'tests': dict.fromkeys(task.tests, b''),
            'agent_timeout_sec': None,
            'resources': dataclasses.replace(task.resources, memory_mb=memory),
        }
    )
    return built.model_copy(update={'harbor_task': blind})


def _look(
    session: _Session,
    tests: Mapping[str, bytes],
    private: Sequence[Path],
    say: Callable[[str], None],
) -> list[str]:
    """Search the whole machine of *session* for a copy of one of the *tests* or of the files
    *private*, and tell *say* what was found. Return what to say of that once more at the end.

    Raises:
        NotReadyError: If it holds tests/test.sh or one of *private*.
    """
    hidden = {f'tests/{name}': text for name, text in tests.items() if text.strip()}
    words = {path.name: path.read_bytes() for path in private if path.is_file()}
    copies, unread = session.copies(hidden | words)
    too = "If it comes with the task's image, every agent can read it too."
    for name in ('tests/test.sh', *words):
        if name in copies:
            raise NotReadyError(
                'The second AI would not be blind here, so it was not started. Its machine holds a '
                f'copy of {name}: {copies[name]}. Take that away. {too}'
            )
    read = ', '.join(f'{name} ({where})' for name, where in copies.items())
    if read:
        say(f'The second AI can read a copy of a file of the tests: {read}. {too}')
    else:
        say('Its whole machine was searched, and it holds no copy of a file of the tests.')
    if unread:
        say(f'What the git history in {", ".join(unread)} holds is not known: git cannot read it.')
    if session.online:
        say('It has the internet, as the agents of the task do, and can find there what is public.')
    return [f'It could read {read}, so it knew part of the tests.'] if read else []


def _prompt(task: HarborTask, online: bool) -> str:
    hooks = '\n'.join(hook.command for hook in task.collect_hooks)
    then = 'Right after it, this collects what else goes to the tests:'
    return Template(_PROMPT.read_text(encoding='utf-8')).substitute(
        network='with the internet' if online else 'without a network',
        seconds=f'{task.agent_timeout_sec or DEFAULT_AGENT_TIMEOUT_S:g}',
        collected=f' {then}\n\n```bash\n{hooks}\n```\n' if hooks else '',
    )


def _keep(files: Mapping[str, bytes], folder: Path, say: Callable[[str], None]) -> None:
    """Write what the session left into the new *folder*, and tell *say* what has no fit name."""
    folder.mkdir(parents=True)
    fit = {name for name in files if re.fullmatch(r'[^./][^/]*', name) and name.isprintable()}
    for name in fit:
        (folder / name).write_bytes(files[name])
    if left := sorted(files.keys() - fit):
        say(f'Not taken, as no answer is called so: {", ".join(map(written_out, left))}')
