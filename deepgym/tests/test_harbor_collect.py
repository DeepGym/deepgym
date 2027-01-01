"""A Harbor task's collect hooks: when they run, as whom, and what the run says of one that fails.

The sandboxes are stand-ins. The program that runs the hooks in them is in
test_harbor_collect_runner.py.
"""

from __future__ import annotations

import itertools
import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym import DeepGym
from deepgym.exceptions import (
    SandboxDiedError,
    SandboxError,
    SandboxExpiredError,
    SandboxUnreachableError,
)
from deepgym.harbor import HarborEnvironment, HarborTask, agent
from deepgym.harbor.collect import CollectHook
from deepgym.harbor.collect_runner import KEPT_BYTES, MARK
from deepgym.sandboxes import ExecResult
from deepgym.traces.schema import environment_sha256
from tests.harbor_folder_support import FOLDER, RUNS, failing, graded
from tests.test_harbor import HELLO
from tests.test_harbor_isolation import _AS_AGENT, _ENCODED, _box, _index, _inner
from tests.test_harbor_task_config import task_folder
from tests.test_sandboxes import FakeSandbox

AGENT, BUILDER = '997', '1001'
OFFLINE = '/usr/bin/nsenter --net='
WORKS = {'exit_code': 0, 'output': '', 'size': 0}
WRONG = {'exit_code': 3, 'output': 'no such table\n', 'size': 14}
OUTPUT = {'artifacts': ({'source': '/out/dump.sql'},)}


def left(*reports: dict[str, object], more: str = '') -> FakeSandbox:
    """An agent's sandbox that greets each shell, where the hooks end in *reports*."""
    said = 'Welcome' + ''.join(f'\n{MARK}{json.dumps(report)}\n' for report in reports) + more
    image = ('/usr/bin/env -0', 'WORDS=two words\0GOCACHE=/root/.cache\0BASH_ENV=/x\0')
    closed = ('stat -L', '\0x/root/.cache\0')  # to an account that DeepGym made
    account_ = ('getent passwd', f'{BUILDER}:{BUILDER}:/home/builder')
    return _box((RUNS, said), image, closed, account_, _ENCODED)


def hooks(*tables: dict[str, object], **update: object) -> dict[str, object]:
    """The fields of a task with these hooks."""
    return {'collect_hooks': tuple(map(CollectHook.model_validate, tables)), **update}


def calls(box: FakeSandbox) -> list[dict[str, object]]:
    """What the program that runs the hooks in *box* was given."""
    said = box.commands[_index(box, RUNS)]
    while not said.startswith('[{'):  # each shell in between quotes it once more
        said = shlex.split(said)[-1]
    return json.loads(said)


def lent(box: FakeSandbox) -> list[str]:
    """The agent's user and the paths that this program was given for root's hooks."""
    said = shlex.split(_inner(box.commands[_index(box, RUNS)]))
    return said[said.index('-c') + 2 : -1]


def account(call: dict[str, object]) -> tuple[str, dict[str, str]]:
    """The user of a hook's *call* and its environment."""
    argv: list[str] = call['argv']  # type: ignore[assignment]
    (uid,) = [word.removeprefix('--reuid=') for word in argv if word.startswith('--reuid=')]
    start = argv.index('-i') + 2  # env -i --
    return uid, dict(word.split('=', 1) for word in argv[start : argv.index('bash')])


# ---------------------------------------------------------------------------
# What a task.toml says
# ---------------------------------------------------------------------------


def test_a_task_keeps_its_hooks_in_their_order(tmp_path: Path) -> None:
    config = (
        '[environment]\ndocker_image = "fixture"\nworkdir = "/app"\n'
        '[[verifier.collect]]\ncommand = "first"\nuser = 1001\ntimeout_sec = 2.5\n'
        '[[verifier.collect]]\ncommand = "second"\nservice = "db"\n'
    )
    task = HarborTask.from_dir(task_folder(tmp_path, config))
    first, second = task.collect_hooks
    assert (first.command, first.user, first.timeout_sec) == ('first', '1001', 2.5)
    assert (first.service, second.service) == ('main', 'db')
    assert (second.user, second.timeout_sec) == (None, 60)
    assert HarborTask.model_validate_json(task.model_dump_json()) == task


@pytest.mark.parametrize(
    'table', ['user = "app"', 'command = 1', 'command = "x"\ntimeout_sec = 0', 'command = "x"\n'
              'timeout_sec = inf', 'command = "x"\nservice = ""'],
)  # fmt: skip
def test_a_hook_that_cannot_run_as_written_is_refused(tmp_path: Path, table: str) -> None:
    config = f'[environment]\ndocker_image = "fixture"\n[[verifier.collect]]\n{table}\n'
    with pytest.raises(ValueError, match='Invalid Harbor task'):
        HarborTask.from_dir(task_folder(tmp_path, config))


def test_only_a_task_with_a_hook_needs_a_new_approval(tmp_path: Path) -> None:
    config = '[environment]\ndocker_image = "fixture"\n'
    folder = task_folder(tmp_path, config)
    without = HarborEnvironment.from_dir(folder)
    assert 'collect_hooks' not in without.model_dump(exclude_defaults=True)['harbor_task']
    (folder / 'task.toml').write_text(f'{config}[[verifier.collect]]\ncommand = "true"\n')
    assert environment_sha256(HarborEnvironment.from_dir(folder)) != environment_sha256(without)


# ---------------------------------------------------------------------------
# When they run, and as whom
# ---------------------------------------------------------------------------


def test_they_run_after_the_script_and_before_its_outputs_are_taken(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    box = left(WORKS, WORKS)
    update = hooks({'command': 'first'}, {'command': "it's $HOME", 'timeout_sec': 1.5})
    result, _ = graded(local_dg, monkeypatch, box, update)
    assert result.passed and result.stderr == 'test log'
    script, ran = _index(box, 'agent.sh'), _index(box, RUNS)
    assert script < ran < _index(box, '-C /app -czf')
    assert [call['argv'][-3:] for call in calls(box)] == [
        ['bash', '-c', 'first'],
        ['bash', '-c', "it's $HOME"],
    ]
    assert [(call['cwd'], call['timeout']) for call in calls(box)] == [('/app', 60), ('/app', 1.5)]


def test_beside_an_offline_agent_they_are_offline(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    box = left(WORKS)
    box.network_blocked = False  # so the agent gets a network of its own, with nobody in it
    graded(local_dg, monkeypatch, box, hooks({'command': 'x'}))
    assert OFFLINE in box.commands[_index(box, RUNS)]


def test_their_program_has_the_time_of_them_all(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    box, limits = left(WORKS, WORKS), []
    run = box.exec

    def noted(command: str, **options: object) -> ExecResult:
        limits.extend([options['timeout']] if RUNS in command else [])
        return run(command, **options)

    monkeypatch.setattr(box, 'exec', noted)
    update = hooks({'command': 'x', 'timeout_sec': 2.5}, {'command': 'y', 'timeout_sec': 40})
    graded(local_dg, monkeypatch, box, update)
    assert limits == [43 + 60]  # and a minute to start them and to end what they left


def test_a_task_without_hooks_runs_nothing_more(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    box = left()
    graded(local_dg, monkeypatch, box)
    assert not any(RUNS in command or 'chown -hR' in command for command in box.commands)


@pytest.mark.parametrize(
    ('agents', 'hooks_user', 'uid', 'home', 'sudo_uid'),
    [
        (None, None, '0', '/home/dgagent', AGENT),
        ('app', None, '0', '/root', AGENT),
        (None, 'root', '0', '/root', AGENT),
        ('app', 'app', AGENT, '/home/dgagent', None),
        ('app', 'builder', BUILDER, '/home/builder', None),
    ],
)
def test_beside_an_isolated_agent_each_runs_as_the_task_says(
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    agents: str | None,
    hooks_user: str | None,
    uid: str,
    home: str,
    sudo_uid: str | None,
) -> None:
    box = left(WORKS)
    update = hooks({'command': 'x', 'user': hooks_user}, agent_user=agents, **OUTPUT)
    task = HarborTask.model_validate({**HarborTask.from_dir(HELLO).model_dump(), **update})
    graded(local_dg, monkeypatch, box, dict(task))
    [call] = calls(box)
    ran_as, env = account(call)
    assert (ran_as, env['HOME'], env.get('SUDO_UID')) == (uid, home, sudo_uid)
    assert ('--no-new-privs' in call['argv']) is (uid == AGENT)  # the others are the image's own
    assert env['WORDS'] == 'two words' and ('GOCACHE' in env) is (uid != AGENT)  # the image's
    assert 'BASH_ENV' not in env
    # The agent's user reads the outputs, and only another account of the image needs the folder.
    assert any('chown -hR' in command for command in box.commands) is (uid != AGENT)
    first = _inner(box.commands[_index(box, RUNS)]).partition('; ')[0]
    opened = first.startswith(_AS_AGENT) and first.endswith(f' chmod 777 {FOLDER}')
    assert opened is (uid == BUILDER)


@pytest.mark.parametrize(
    ('command', 'user', 'names'),
    [
        ('pg_dump app > /tmp/dump.sql', None, ['/tmp/dump.sql']),
        ('pg_dump app > /tmp/dump.sql', 'builder', []),
        ('curl localhost:8000/save', None, []),
    ],
)
def test_a_hook_of_root_can_write_to_the_outputs_it_names(
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    user: str | None,
    names: list[str],
) -> None:
    box = left(WORKS)
    update = hooks({'command': command, 'user': user}, artifacts=({'source': '/tmp/dump.sql'},))
    task = HarborTask.model_validate({**HarborTask.from_dir(HELLO).model_dump(), **update})
    graded(local_dg, monkeypatch, box, dict(task))
    assert lent(box) == [AGENT, *names]


# ---------------------------------------------------------------------------
# What the run says of one that fails
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('report', 'said'),
    [
        (WRONG, 'ended with exit code 3. It printed:\nno such table'),
        ({**WRONG, 'output': ' \n'}, 'ended with exit code 3 and printed nothing'),
        ({**WRONG, 'exit_code': None}, 'was stopped at its limit of 60 s. It printed:\n'
                                       'no such table'),
        ({**WRONG, 'size': 30_000_000}, f'ended with exit code 3. It printed, the last '
                                        f'{KEPT_BYTES:,} of 30,000,000 bytes:\nno such table'),
    ],
)  # fmt: skip
def test_a_failed_hook_is_named_and_the_run_goes_on(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, report: dict[str, object], said: str
) -> None:
    update = hooks({'command': 'dump\nall'}, {'command': 'second'})
    result, _ = graded(local_dg, monkeypatch, left(report, WORKS), update)
    assert result.passed
    assert result.stderr == f'The collect hook `dump\\nall` {said}\ntest log'


def test_what_does_not_run_is_named_in_its_place(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    box = left(WRONG)
    failing(box, 'user=gone', ExecResult(2, ''))
    update = hooks(
        {'command': 'dump', 'service': 'db'}, {'command': 'mine'}, {'command': 'x', 'user': 'gone'}
    )
    result, _ = graded(local_dg, monkeypatch, box, update)
    assert [call['argv'][-1] for call in calls(box)] == ['mine']
    assert result.stderr.splitlines() == [
        "The collect hook `dump` did not run: it is for the service 'db', and DeepGym starts "
        'only main',
        'The collect hook `mine` ended with exit code 3. It printed:',
        'no such table',
        "The collect hook `x` did not run: Cannot resolve Harbor user 'gone' in the task image",
        'test log',
    ]


def test_without_one_that_can_run_nothing_is_started(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    box = left()
    result, _ = graded(local_dg, monkeypatch, box, hooks({'command': 'dump', 'service': 'db'}))
    assert 'did not run' in result.stderr
    assert not any(RUNS in command for command in box.commands)


@pytest.mark.parametrize('code', [1, 0])
def test_one_that_nothing_is_known_of_is_named_and_the_run_goes_on(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    broken = ExecResult(code, f'{MARK}{json.dumps(WORKS)}\nTraceback: no memory')
    box = failing(left(), RUNS, broken)
    update = hooks({'command': 'first'}, {'command': 'second'})
    result, _ = graded(local_dg, monkeypatch, box, update)
    assert result.passed and '`first`' not in result.stderr
    said = f'`second` has no report. The program that runs the hooks ended with exit code {code}'
    assert said in result.stderr and 'no memory' in result.stderr


def test_a_failed_hook_is_named_also_where_the_outputs_cannot_be_taken(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    box = failing(left(WRONG), '-C /app -czf', ExecResult(1, 'the disk is full'))
    result, _ = graded(local_dg, monkeypatch, box, hooks({'command': 'dump'}))
    assert result.score == 0 and 'the disk is full' in result.output
    assert '`dump` ended with exit code 3' in result.stderr


LOST = SandboxError('Lost a command')
LOST.__cause__ = ConnectionError('no route to the provider')


@pytest.mark.parametrize('place', ['user=builder', RUNS], ids=['its account', 'the hook itself'])
@pytest.mark.parametrize(
    ('failure', 'judged'),
    [
        (SandboxDiedError('out of memory'), True),
        (SandboxUnreachableError('no answer'), False),
        (SandboxExpiredError('its lifetime was up'), False),
        (LOST, False),
    ],
    ids=['died', 'unreachable', 'expired', 'lost'],
)
def test_a_sandbox_that_fails_under_a_hook_ends_the_run(
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    place: str,
    failure: Exception,
    judged: bool,
) -> None:
    # The clock goes on by a second at each look, and the script takes one of three. On the real
    # clock the run takes a millisecond, so a pause in the script would count as stalling.
    monkeypatch.setattr(agent, 'time', SimpleNamespace(monotonic=itertools.count().__next__))
    box = failing(left(), place, failure)
    result, _ = graded(local_dg, monkeypatch, box, hooks({'command': 'dump', 'user': 'builder'}))
    assert result.score == 0 and result.has_verdict is judged
    assert result.metrics is not None and result.metrics['failure_phase'] == 'collect'
