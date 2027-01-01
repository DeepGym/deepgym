"""The live sandbox tests start only on a provider the run names.

The plans below cover the live test files, tests/test_*_live.py, and the imported Docker
task. A test in any other file that opens a provider by name is not seen here. The agent
live tests in tests/agents have switches of their own; the last test here checks the
Modal case of the CLI smoke.
"""

import os
import re
import shlex
import subprocess
import sys
import types
from collections.abc import Iterator
from pathlib import Path

import pytest

import deepgym
from tests.agents import test_live as live_agents
from tests.live_providers import needs_live
from tests.test_import_mimo_rl import _LIVE_ID
from tests.test_sandboxes import _fake_tool

_needs_sh = pytest.mark.skipif(os.name == 'nt', reason='the stand-in commands are shell scripts')

_TESTS = Path(__file__).parent
_LIVE_TESTS = [
    *sorted(str(path) for path in _TESTS.glob('test_*_live.py')),
    f'{_TESTS / "test_import_mimo_rl.py"}::test_live_docker_task',
]
_PROVIDER = re.compile(r'\[(apple|docker|modal|e2b|daytona)\b')


def _label(test: str) -> str:
    """The file of a test id, with the provider if that is the test's first parameter."""
    file = Path(test.split('::')[0]).name
    provider = _PROVIDER.search(test)
    return f'{file}[{provider.group(1)}]' if provider else file


def _stand_ins(folder: Path, calls: Path) -> None:
    """Put a docker and a container command in *folder* that start nothing.

    Each answers like a running runtime and writes its call to *calls*.
    """
    calls.touch()
    for command in ('docker', 'container'):
        record = f'echo {command} "$@" >> {shlex.quote(str(calls))}'
        _fake_tool(folder, command, f'{record}\necho running')


def _plan(tmp_path: Path, named: str) -> tuple[set[str], str]:
    """What a run that names *named* would do with the live tests.

    Returns the tests it would start, by file and provider, and the container commands it
    called while collecting them. Nothing starts: pytest only plans the run, and stand-ins
    take the place of the container commands. The run has a Daytona key and the imported
    Docker task, so naming no provider is all that keeps a test from starting.
    """
    calls = tmp_path / 'calls'
    _stand_ins(tmp_path, calls)
    (tmp_path / '.deepgym/environments/mimo_code' / _LIVE_ID).mkdir(parents=True)
    env = {
        **os.environ,
        'DEEPGYM_LIVE_PROVIDERS': named,
        'DAYTONA_API_KEY': 'not-a-key',
        'HOME': str(tmp_path),
        'PATH': os.pathsep.join([str(tmp_path), os.environ['PATH']]),
    }
    # Options of the outer run, such as parallel workers, would hide the plan.
    env.pop('PYTEST_ADDOPTS', None)
    command = [sys.executable, '-m', 'pytest', '--setup-plan', '-q', '-p', 'no:cacheprovider']
    run = subprocess.run(
        [*command, *_LIVE_TESTS], cwd=_TESTS.parent, env=env, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stdout + run.stderr
    planned = [line.split()[0] for line in run.stdout.splitlines() if '::test_' in line]
    return {_label(test) for test in planned}, calls.read_text()


@_needs_sh
def test_a_run_that_names_no_provider_starts_no_live_test_and_calls_no_runtime(
    tmp_path: Path,
) -> None:
    tests, calls = _plan(tmp_path, named='')

    assert tests == set()
    assert calls == ''


@_needs_sh
def test_a_run_starts_live_tests_on_the_providers_it_names_and_on_no_other(
    tmp_path: Path,
) -> None:
    tests, _ = _plan(tmp_path, named='docker, daytona')

    assert tests == {
        'test_sandboxes_live.py[docker]',
        'test_sandboxes_live.py[daytona]',
        'test_harbor_live.py[docker]',
        'test_harbor_collect_live.py[docker]',
        'test_isolation_live.py',
        'test_computer_use_live.py',
        'test_import_mimo_rl.py',
        'test_old_systems_live.py',
        'test_signals_live.py',
        'test_upload_live.py',
    }


@pytest.mark.parametrize('provider', ['apple', 'docker'])
def test_a_test_that_starts_a_container_here_keeps_to_one_worker(provider: str) -> None:
    """Wherever the test is: needs_live hands out the group with the other marks."""
    groups = [mark.args for mark in needs_live(provider) if mark.name == 'xdist_group']

    assert groups == [('live-containers',)]


def test_every_live_test_runs_in_the_developers_home() -> None:
    """A live test runs where its provider's CLI is logged in and its imported tasks are: each one
    is marked developer_home, so none is left once those are deselected."""
    command = [sys.executable, '-m', 'pytest', '--collect-only', '-q', '-p', 'no:cacheprovider']
    tests = [*_LIVE_TESTS, str(_TESTS / 'agents' / 'test_live.py')]
    env = {name: value for name, value in os.environ.items() if name != 'PYTEST_ADDOPTS'}
    run = subprocess.run(
        [*command, '-m', 'not developer_home', *tests],
        cwd=_TESTS.parent,
        env=env,
        capture_output=True,
        text=True,
    )

    assert re.search(r'^no tests collected \([1-9]\d* deselected\)', run.stdout, re.M), run.stdout


@pytest.fixture(scope='module', params=['', 'daytona'])
def named(request: pytest.FixtureRequest) -> Iterator[str]:
    """The providers named by a shell that also exports a Daytona key.

    Module scope puts both in place before the fixtures that start each test, as a shell
    would.
    """
    with pytest.MonkeyPatch.context() as shell:
        shell.setenv('DAYTONA_API_KEY', 'not-a-key')
        shell.setenv('DEEPGYM_LIVE_PROVIDERS', request.param)
        yield request.param


def test_a_test_sees_the_daytona_key_only_in_a_run_that_names_daytona(named: str) -> None:
    # A client in auto mode picks Daytona when it sees a key, so a key the shell exports
    # would turn an ordinary test into a paid run.
    assert ('DAYTONA_API_KEY' in os.environ) == (named == 'daytona')


@pytest.mark.live_agents
def test_an_opted_in_agent_test_keeps_the_daytona_key(named: str) -> None:
    assert 'DAYTONA_API_KEY' in os.environ


def test_an_opted_in_modal_cli_case_skips_only_where_modal_cannot_reach_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """modal 1.6, the newest that installs on Python 3.10, can only block all egress: the case
    skips there, and with modal 1.7's OutboundRoute it goes on to open a sandbox."""
    for name in (
        'MODAL_TOKEN_ID',
        'MODAL_TOKEN_SECRET',
        'DEEPGYM_CLI_MODAL_IMAGE',
        'ANTHROPIC_API_KEY',
        'DEEPGYM_CLAUDE_MODEL',
    ):
        monkeypatch.setenv(name, 'not-a-key')
    monkeypatch.setenv('DEEPGYM_LIVE_CLI_AGENTS', '1')
    modal = types.ModuleType('modal')
    monkeypatch.setitem(sys.modules, 'modal', modal)

    def no_run(**options: object) -> None:
        raise AssertionError('the case went on to open a Modal sandbox')

    monkeypatch.setattr(deepgym, 'DeepGym', no_run)

    with pytest.raises(pytest.skip.Exception, match='needs modal 1.7 or newer'):
        live_agents.test_cli_snapshot_roundtrip('modal', 'anthropic')

    monkeypatch.setattr(modal, 'OutboundRoute', object, raising=False)
    with pytest.raises(AssertionError, match='went on to open a Modal sandbox'):
        try:
            live_agents.test_cli_snapshot_roundtrip('modal', 'anthropic')
        except pytest.skip.Exception as skipped:  # uncaught, it would show this test as skipped
            pytest.fail(f'skipped though modal has OutboundRoute: {skipped}')
