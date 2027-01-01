"""``--second-ai claude`` for a Harbor task: a session at E2B that has no tests, and its scripts."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import sys
import tarfile
from itertools import count
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.cli_answers import answers_place
from deepgym.core import DeepGym
from deepgym.exceptions import SandboxDiedError, SandboxError
from deepgym.factory import second_ai_harbor
from deepgym.harbor import HarborEnvironment
from deepgym.models import RunResult
from deepgym.qa.answer_questions import questions_beside
from deepgym.qa.failed_cases import cases_beside
from deepgym.qa.solution_signs import blob_id
from tests import test_builder
from tests.agents.test_cli import stream
from tests.harbor_cli_support import StandIn, cli_service  # noqa: F401
from tests.test_factory import _cli
from tests.test_harbor_answers import _AWK, _FIXED, _WORD
from tests.test_harbor_answers import task as task_fixture  # noqa: F401

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.

_KEY = 'my-own-key-a1b2c3d4'
_GRADER = 'grep -qx 4 sum.txt || { echo "the sum is not 4"; exit 1; }\n'
_CASES = '{"in.txt": 4, "empty.txt": 0}\n'
_ANSWERS = {
    'right_1.sh': _AWK,
    'wrong_1.sh': _FIXED,
    'answers.json': json.dumps({'wrong_1': {'mistake': 'It never reads in.txt.'}}),
}
_ASK = ('--mode', 'e2b', '--second-ai', 'claude')


class Machine:
    """The machine at E2B: what it holds, what Claude Code leaves there, and all that it is told."""

    def __init__(self, service: StandIn, monkeypatch: pytest.MonkeyPatch) -> None:
        self._service, self.told = service, list[str]()
        self.holds: dict[str, list] = {'files': [], 'blobs': [], 'unread': []}
        self.leaves(_ANSWERS)
        self.ends()
        upload, run = service.agent.upload, service.agent.exec
        monkeypatch.setattr('tests.harbor_cli_support.stream', lambda _: self._events)
        service.agent.answers[:0] = [('', ''), ('', '')]

        def uploaded(content: bytes, path: str) -> None:
            self.told += [path, content.decode()]
            upload(content, path)

        def uploaded_together(files: list[tuple[bytes, str]]) -> bool:
            self.told.append(f'{len(files)} files at once')
            return [uploaded(*file) for file in files] != []

        def ran(command: str, **options: object) -> object:
            self.told.append(command)
            search = ('--batch-all-objects', json.dumps(self.holds))
            service.agent.answers[:2] = [search, ('base64 /opt', self._left)]
            return run(command, **options)

        monkeypatch.setattr(service.agent, 'upload', uploaded)
        monkeypatch.setattr(service.agent, 'upload_together', uploaded_together, raising=False)
        monkeypatch.setattr(service.agent, 'exec', ran)

    def leaves(self, files: dict[str, str]) -> None:
        packed = io.BytesIO()
        with tarfile.open(fileobj=packed, mode='w:gz') as archive:
            archive.add(Path(__file__).parent, 'logs/artifacts/answers', recursive=False)
            for name, text in files.items():
                entry = tarfile.TarInfo(f'logs/artifacts/answers/{name}')
                entry.size = len(text)
                archive.addfile(entry, io.BytesIO(text.encode()))
        self._left = base64.b64encode(packed.getvalue()).decode()

    def ends(self, said: str = 'Line 2 can be read in two ways.', *, error: bool = False) -> None:
        first, *others, last = stream('claude')
        end = last | {'is_error': error, 'result': said}
        self._events = [first | {'model': 'claude-served'}, *others, end]

    @property
    def argv(self) -> list[str]:
        """The command line of Claude Code. Empty if it was not started."""
        return self._service.config.get('argv', [])

    @property
    def limit_s(self) -> float | None:
        return self._service.config['timeout']


@pytest.fixture
def machine(service: StandIn, monkeypatch: pytest.MonkeyPatch) -> Machine:
    monkeypatch.setenv('ANTHROPIC_API_KEY', _KEY)
    clock = Mock()  # Each session has a folder by its second, and here two begin in one.
    clock.now.return_value.strftime.side_effect = map(str, count())
    monkeypatch.setattr('deepgym.cli_second_ai.datetime', clock)
    size = Mock(cpu_count=2, memory_mb=4096)
    monkeypatch.setattr(sys.modules['e2b'].Sandbox, 'get_info', lambda _: size, raising=False)
    return Machine(service, monkeypatch)


@pytest.fixture
def task(task_fixture: Path) -> Path:  # noqa: F811
    (task_fixture / 'tests/test.sh').write_text(_GRADER)
    (task_fixture / 'tests/cases.json').write_text(_CASES)
    config = '[environment]\ndocker_image = "fixture"\nworkdir = "/app"\nallow_internet = false\n'
    (task_fixture / 'task.toml').write_text(config)
    return task_fixture


def _qa(task: Path, capsys: pytest.CaptureFixture[str], *more: str) -> tuple[int, str]:
    capsys.readouterr()
    code = _cli('qa', str(task), '--reruns', '0', *(more or _ASK))
    said = capsys.readouterr()
    return code, said.out + said.err


def test_its_scripts_are_graded_and_say_who_wrote_them(
    task: Path, machine: Machine, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, said = _qa(task, capsys)

    assert code == 2
    assert (
        '2 to settle, as the verifier does not see them as meant:\n'
        '    claude/right_1.sh is meant as right and scored 0\n'
        '    claude/wrong_1.sh is meant as wrong and scored 1\n'
        '      What is wrong with it, by claude-served: It never reads in.txt.\n'
    ) in said
    assert machine.argv[machine.argv.index('--model') + 1] == second_ai_harbor.MODEL
    assert machine.argv[machine.argv.index('--effort') + 1] == 'max'
    assert 'without a network and for at most 1800 seconds.' in machine.argv[-1]
    assert machine.limit_s > 19 * 3600  # Without one, the session would end as this host sleeps.
    before = said.partition('Claude Code writes now, with claude-opus-5-6, ')[0]
    assert 'Its model provider then gets the instruction, the solution and what it reads ' in before
    assert 'was searched, and it holds no copy of a file of the tests.\n' in before
    (record,) = (tmp_path / 'reports').glob('*.second-ai/*/session.jsonl')
    assert f'What it does, as it goes: {record}\n' in said
    assert record.read_text().count('\n') == len(stream('claude'))
    assert '2 files at once' in machine.told  # The instruction and the solution.
    assert '/check/instruction.md' in machine.told  # Its name for whoever made the task.
    told = ''.join(machine.told)
    assert _KEY not in told + record.read_text()
    assert 'chmod -R 755 /check /solution' in told  # Its user need not be root.
    assert '> Line 2 can be read in two ways.\n' in said.rpartition('.questions.txt\n')[2]
    (asked,) = (tmp_path / 'reports').glob('*.questions.txt')
    assert 'by claude-served: It never reads in.txt.\n' in asked.read_text()


def test_neither_the_tests_nor_what_they_printed_reach_its_machine_in_any_session(
    task: Path, machine: Machine, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _qa(task, capsys)
    (asked,) = (tmp_path / 'reports').glob('*.questions.txt')
    assert 'want 4' in asked.read_text()
    for name, meant in (('right_1', 'wrong'), ('wrong_1', 'open')):
        assert _cli('settle', str(task), name, '--as', meant, *_WORD) == 0
    machine.leaves({'right_1.sh': 'echo 4.0 > sum.txt\n'})

    _, said = _qa(task, capsys)

    assert 'claude-2/right_1.sh is meant as right and scored 0' in said
    told = '\n'.join(machine.told)
    assert told.count('Write the requested output.') == 2 == told.count('python3 sum.py in.txt')
    for hidden in (_GRADER, _CASES, 'want 4', 'It never reads in.txt.', 'Ada'):
        assert hidden.strip() not in told, hidden
    assert not any(part in told for part in ('tests/cases.json', asked.name, _AWK, _FIXED))


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize(
    ('kind', 'one', 'what'),
    [
        ('files', _sha256(_GRADER), 'tests/test.sh: /opt/x'),
        ('blobs', blob_id(_GRADER.encode()), 'tests/test.sh: the history in /opt/x'),
        ('blobs', blob_id(_GRADER.encode(), sha256=True), 'tests/test.sh: the history in /opt/x'),
        ('files', _sha256('What the tests printed'), '{}.questions.txt: /opt/x'),
        ('files', _sha256('What a case says'), '{}.cases.txt: /opt/x'),
    ],
)
def test_a_machine_that_holds_the_grader_or_its_words_gets_no_session(
    task: Path, machine: Machine, capsys: pytest.CaptureFixture[str], kind: str, one: str, what: str
) -> None:
    report = answers_place(task)
    report.parent.mkdir()
    questions_beside(report).write_text('What the tests printed')
    cases_beside(report).write_text('What a case says')
    machine.holds[kind] = [('0' * 64, '/other'), (one, '/opt/x')]

    code, said = _qa(task, capsys)

    refused = 'The second AI would not be blind here, so it was not started. Its machine holds a '
    what = what.format(report.stem)
    assert code == 2 and f'Error: {refused}copy of {what}. Take that away.' in said
    assert not machine.argv and not [*report.parent.glob('*.second-ai')]


def test_what_else_it_can_read_of_the_tests_is_said_before_and_after(
    task: Path, machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    config = (task / 'task.toml').read_text()
    (task / 'task.toml').write_text(config.replace('allow_internet = false\n', ''))
    machine.holds |= {'files': [(_sha256(_CASES), '/app/\x1b[2J')], 'unread': ['/app/.git']}

    _, said = _qa(task, capsys)

    before, _, after = said.partition('Claude Code writes now')
    read = 'tests/cases.json (/app/\\x1b[2J)'
    assert f'The second AI can read a copy of a file of the tests: {read}. If it comes ' in before
    assert 'What the git history in /app/.git holds is not known: git cannot read it.\n' in before
    assert 'It has the internet, as the agents of the task do, ' in before
    assert f'\nIt could read {read}, so it knew part of the tests.\n' in after
    assert 'with the internet and for at most 1800 seconds.' in machine.argv[-1]


def test_a_login_that_cannot_use_the_model_is_told_the_way_out(
    task: Path, machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    machine.leaves({})
    machine.ends('There is an issue with the selected model', error=True)

    code, said = _qa(task, capsys, *_ASK[:-1], 'claude-sonnet-5-6')

    assert code == 2 and said.endswith(
        'Error: The second AI ended without an answer. There is an issue with the selected model. '
        'If your login or key cannot use claude-sonnet-5-6, give --second-ai the full name of '
        'another model.\n'
    )


def test_answers_that_a_broken_off_session_left_are_graded(
    task: Path, machine: Machine, capsys: pytest.CaptureFixture[str]
) -> None:
    others = {'.a.sh': _AWK, 'tries/right_9.sh': _AWK, 'wrong_\x1b[2J.sh': _AWK, 'notes': 'x'}
    machine.leaves(_ANSWERS | others)
    machine.ends('The limit is reached', error=True)

    _, said = _qa(task, capsys)

    early = 'The second AI ended early, so some of its answers can be missing. The limit is reached'
    assert f'{early}\n' in said and 'claude/wrong_1.sh is meant as wrong and scored 1' in said
    left = '.a.sh, tries/right_9.sh, wrong_\\x1b[2J.sh'
    assert f'Not taken, as no answer is called so: {left}\n' in said
    assert 'Not taken from claude: notes (an answer to sums is a .sh file)\n' in said


def test_a_machine_that_ends_as_it_gets_its_files_gets_no_session(
    task: Path, machine: Machine, service: StandIn, capsys: pytest.CaptureFixture[str]
) -> None:
    service.agent.upload_together = Mock(side_effect=SandboxDiedError('E2B has ended it.'))

    code, said = _qa(task, capsys)

    assert code == 2 and said.endswith('Error: E2B has ended it.\n') and not machine.argv


def test_a_machine_that_is_gone_does_not_hide_why_the_session_ended(
    task: Path,
    machine: Machine,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def gone(_: object) -> None:
        raise SandboxError('E2B does not know this sandbox.')

    monkeypatch.setattr(second_ai_harbor._Session, 'answers', gone)
    assert 'without an answer. E2B does not know this sandbox. If your' in _qa(task, capsys)[1]

    machine.ends('The limit is reached.', error=True)
    assert 'ended without an answer. The limit is reached. If your' in _qa(task, capsys)[1]


def test_neither_it_nor_its_scripts_run_anywhere_but_at_e2b(
    task: Path,
    machine: Machine,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code, said = _qa(task, capsys, '--mode', 'local', *_ASK[2:])
    assert code == 2 and said.endswith('run there only. Add --mode e2b\n')
    assert 'QA runs once first' not in said and not machine.argv
    _qa(task, capsys)
    asked = questions_beside(answers_place(task))
    waiting = asked.read_text()
    ran, run = list[str](), DeepGym.run

    def noted(dg: DeepGym, env: HarborEnvironment, answer: str, **options: object) -> RunResult:
        ran.append(answer)
        return run(dg, env, answer, **options)

    monkeypatch.setattr(DeepGym, 'run', noted)

    code, said = _qa(task, capsys, '--mode', 'local')

    kept = 'claude/right_1.sh, claude/wrong_1.sh'
    assert f'answers: none was graded, as 2 may run with --mode e2b only: {kept}\n' in said
    assert code == 2 and ran and not {_AWK, _FIXED} & {*ran}
    assert asked.read_text() == waiting  # They still wait for a person.


@pytest.mark.parametrize(('own', 'given'), [(None, 4096), (2048, 4096), (8192, 8192)])
def test_its_machine_has_room_for_claude_code_and_no_time_limit_of_the_tasks(
    task: Path, machine: Machine, own: int | None, given: int
) -> None:
    limits = '[agent]\ntimeout_sec = 60\n' + (task / 'task.toml').read_text()
    (task / 'task.toml').write_text(f'{limits}memory_mb = {own}\n' if own else limits)

    env = second_ai_harbor._without_tests(HarborEnvironment.from_dir(task), DeepGym(mode='e2b'))

    assert env.harbor_task.resources.memory_mb == given
    assert env.harbor_task.agent_timeout_sec is None
    assert env.harbor_task.tests == {'test.sh': b'', 'cases.json': b''}
