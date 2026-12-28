"""Run the build command with an installed fake CLI and the real local QA gate."""

import json
import os
import shlex
import sys
from difflib import unified_diff
from itertools import pairwise
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.cli import main
from deepgym.console.episode_store import read_held_traces
from deepgym.exceptions import SandboxDiedError
from deepgym.factory.build_store import load_builds, read_events
from deepgym.factory.builder_process import run_cli
from deepgym.registry import load_environment_dir
from deepgym.traces.schema import environment_sha256
from tests.build_records import a_report

# The host's own CLI homes are the test's: a build reads its login there and must not write.
pytestmark = pytest.mark.usefixtures('bare_host')

_SOURCE = 'https://github.com/DeepGym/deepgym/commit/3a5f086e950453e56389d8c5f673b007f7900e96'
_NO_SDK = "No module named 'modal'"
_DISK_FULL = 'No space left on device'
_OUT_OF_MEMORY = 'the verifier ran the sandbox out of memory'
_CASES = [[10, 3, 1, 0.3], [10, 3, 2, 1 - 21 / 45]]
_REFERENCE = """from math import comb
def pass_at_k(n, c, k):
    return 1 - comb(n - c, k) / comb(n, k)
"""
_SHORTCUT = 'def pass_at_k(n, c, k):\n    return c / n\n'
_VERIFIER = """import math
from pathlib import Path
from deepgym_solution import apply_patch, load_files, solution_source
def verify(solution_path, test_cases_path=None):
    name = 'estimator.py'
    baseline = {name: Path(__file__).with_name(name).read_text()}
    try:
        files = apply_patch(solution_source(solution_path), baseline)
    except ValueError:
        return {'score': 0, 'passed': False, 'error_type': 'patch_apply_failed'}
    estimate = getattr(load_files(files, name), 'pass_at_k', None)
    cases = []
    for n, c, k, want in CASES:
        got = estimate(n, c, k) if callable(estimate) else None
        cases.append({
            'id': f'pass_at_{k}', 'input_summary': repr((n, c, k)), 'expected_summary': repr(want),
            'actual_summary': repr(got) if callable(estimate) else 'no callable pass_at_k',
            'passed': type(got) in (float, int) and math.isclose(got, want),
        })
    correct = [case['passed'] for case in cases]
    score = 1.0 if all(correct) else 0.0
    return {'score': score, 'passed': score >= 0.5, 'cases': cases}
"""

_AGENT = """import json, os, shutil, signal, subprocess, sys
from pathlib import Path
if sys.argv[1:] == ['--version']:
    sys.exit(print('2.1.352 (Claude Code)'))
config = json.loads(Path(__file__).with_suffix('.json').read_text())
source = Path(config['source'])
assert repr(str(source)) in sys.argv[-1]
guide = Path('CLAUDE.md' if 'claude' in Path(__file__).name else 'AGENTS.md')
assert guide.name in sys.argv[-1] and 'controls/must_zero/' in guide.read_text()
Path('argv.json').write_text(json.dumps(sys.argv[1:]))
Path('env.json').write_text(json.dumps(dict(os.environ)))
print(json.dumps({'type': 'message', 'text': 'Inspecting recorded cases'}))
if config['kind'] == 'crash':
    sys.exit(17)
if config['kind'] == 'killed_by_sigint':  # As Ctrl-C ends a CLI that has the terminal.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    os.kill(os.getpid(), signal.SIGINT)
if config['kind'] == 'exits_130':  # A CLI that catches the interrupt and exits for it.
    sys.exit(130)
if config['kind'] != 'empty':
    shutil.copytree(source, 'envs/pass_at_k')
    if config['kind'] != 'missing_source':
        Path('SOURCE.md').write_text(config['note'])
    if config['kind'] == 'good':
        qa = subprocess.run(['deepgym', 'qa', 'envs/pass_at_k', '--mode', 'local'],
                            stdout=subprocess.PIPE, check=True, text=True)
        (saved,) = Path('qa').glob('pass_at_k-*.json')  # A folder's report, by its folder.
        failed = saved.with_suffix('.cases.txt')
        assert qa.stdout.endswith(f'{failed.resolve()}\\n') and 'pass_at_2' in failed.read_text()
        preview = json.loads(saved.read_text())
        assert preview['status'] == 'pass'
        assert preview['folder'] == str(Path('envs/pass_at_k').resolve())
        # Only the builder can grade: its sandbox keeps the agent from running the gym itself.
        checked = subprocess.run(['deepgym', 'check', 'envs/pass_at_k'], capture_output=True,
                                 text=True)
        assert checked.returncode == 2 and 'use deepgym qa envs/NAME' in checked.stderr
    if config['kind'] == 'set_aside':  # A first try the agent gave up. It may not delete it.
        Path('envs/first_try').mkdir()
        why = 'It has not-a-real-\\x00ANTHROPIC_API_KEY.\\n'
        Path('envs/first_try/SET_ASIDE.md').write_text(why)
    if config['kind'] == 'two_gyms':
        Path('envs/first_try').mkdir()
    if config['kind'] in ('survivor', 'escaped'):  # Left running after the CLI exits.
        escaped = config['kind'] == 'escaped'
        child = subprocess.Popen([sys.executable, config['survivor'], config['kind']],
                                 start_new_session=escaped,
                                 stdout=subprocess.DEVNULL if escaped else None)
        Path('survivor.pid').write_text(str(child.pid))
    if config['kind'] == 'planted_git':
        planted = Path('envs/pass_at_k/repo/.git')
        planted.mkdir()
        (planted / 'config').write_text(f'[core]\\n\\tfsmonitor = touch {config["marker"]}\\n')
print(json.dumps({'type': 'result', 'text': 'Finished'}))
"""


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """Export a known gym from the pass@k change's test_known_values."""
    folder = tmp_path / 'pass at k'
    controls = folder / 'controls' / 'must_zero'
    controls.mkdir(parents=True)
    (folder / 'task.md').write_text('Implement pass_at_k for valid counts.')
    metadata = {'name': 'pass_at_k', 'type': 'coding', 'support_files': ['repo/estimator.py']}
    (folder / 'metadata.json').write_text(json.dumps(metadata))
    (folder / 'repo').mkdir()
    baseline = '# No estimator yet.\n'
    (folder / 'repo' / 'estimator.py').write_text(baseline)

    def patch(answer: str) -> str:
        return ''.join(
            unified_diff(
                baseline.splitlines(True),
                answer.splitlines(True),
                fromfile='a/estimator.py',
                tofile='b/estimator.py',
            )
        )

    (folder / 'reference_solution.diff').write_text(patch(_REFERENCE))
    (folder / 'verifier.py').write_text(f'CASES = {_CASES!r}\n' + _VERIFIER)
    (controls / 'single_draw.diff').write_text(patch(_SHORTCUT))
    return folder


def _install(
    agent: str, source: Path, kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Put only the fake agent ahead of the user's CLI and isolate all persisted data."""
    fake = tmp_path / agent
    fake.write_text(f'#!{sys.executable}\n' + _AGENT)
    fake.chmod(0o755)
    # Exercise the real QA entry point in the agent process against this checkout: the build's
    # <id>/bin/deepgym starts the deepgym in this Python's scripts folder, here this one, not the
    # deepgym the test's Python has installed, which may be another checkout.
    cli = tmp_path / 'deepgym'
    library = Path(__file__).resolve().parents[1] / 'src'
    cli.write_text(
        f'#!{sys.executable}\nimport sys\nsys.path.insert(0, {str(library)!r})\n'
        'from deepgym.cli import main\nmain()\n'
    )
    cli.chmod(0o755)
    monkeypatch.setattr(
        'deepgym.factory.builder_path.sysconfig', Mock(get_path=Mock(return_value=str(tmp_path)))
    )
    if os.name == 'nt':
        fake.with_suffix('.cmd').write_text(f'@"{sys.executable}" "{fake}" %*\n')
        cli.with_suffix('.cmd').write_text(f'@"{sys.executable}" "{cli}" %*\n')
    monkeypatch.setenv('PATH', os.pathsep.join([str(tmp_path), os.environ['PATH']]))
    for key in ('ANTHROPIC_API_KEY', 'CODEX_API_KEY'):  # Each CLI's login on the host.
        monkeypatch.setenv(key, f'not-a-real-{key}')
    fake.with_suffix('.json').write_text(
        json.dumps(
            {
                'source': str(source),
                'kind': kind,
                'marker': str(tmp_path / 'fsmonitor-ran'),
                'survivor': str(tmp_path / 'survivor.py'),
                'note': f'{_SOURCE}\nParent: 8d39c9ee288bff601549163253cbbc9a2b1d3cd1. '
                'The change introduced pass_at_k. The fixture starts without the estimator. '
                'test_known_values records the expected single-draw and two-draw probabilities.',
            }
        )
    )
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'qa'))
    monkeypatch.setattr('deepgym.console.episode_store.DEFAULT_DB_PATH', tmp_path / 'console.db')


@pytest.mark.parametrize(
    ('agent', 'headless', 'kind', 'code'),
    [
        ('codex', True, 'good', 0),
        ('claude', False, 'good', 0),  # The interactive CLI asks the builder for QA too.
        ('claude', True, 'set_aside', 0),
        ('claude', False, 'two_gyms', 2),
        ('claude', True, 'bad', 1),
        ('claude', False, 'crash', 2),
        ('codex', True, 'empty', 2),
        ('claude', True, 'missing_shortcut', 2),
        ('claude', False, 'missing_source', 2),
        ('codex', True, 'crash', 2),
    ],
)
def test_build(
    agent: str,
    headless: bool,
    kind: str,
    code: int,
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    builds_dir: Path,
) -> None:
    _install(agent, source, kind, tmp_path, monkeypatch)
    launch = Mock(wraps=run_cli)
    monkeypatch.setattr('deepgym.factory.builder_steps.run_cli', launch)
    if kind == 'bad':
        path = source / 'verifier.py'
        path.write_text(
            path.read_text().replace(
                'if all(correct) else 0.0', 'if all(correct) else 0.5 if any(correct) else 0.0'
            )
        )
    if kind == 'missing_shortcut':
        (source / 'controls' / 'must_zero').rename(source / 'controls' / 'must_fail')
    workspace = tmp_path / 'output'
    args = [
        'deepgym',
        'build',
        str(source),
        '--agent',
        agent,
        '--mode',
        'local',
        '--out',
        str(workspace),
        '--unsafe-local-qa',
    ]
    if headless:
        args.append('--headless')
    monkeypatch.setattr(sys, 'argv', args)
    if code:
        with pytest.raises(SystemExit) as exit_info:
            main()
        assert exit_info.value.code == code
    else:
        main()
    out, err = capfd.readouterr()
    assert err.count('WARNING: with --unsafe-local-qa, what the agent writes') == 1
    assert str(workspace) in out
    argv = json.loads((workspace / 'argv.json').read_text())
    launch.assert_called_once()
    assert launch.call_args.kwargs.get('timeout') is None
    options = argv[: argv.index('--')]
    effort = ('--effort', 'max') if agent == 'claude' else ('-c', 'model_reasoning_effort="ultra"')
    assert effort in pairwise(options)
    forbidden = {'--bare', '--max-turns', '--timeout', '--max-budget-usd'}
    assert forbidden.isdisjoint(option.partition('=')[0] for option in options)
    assert ('--json' in argv or 'stream-json' in argv) == headless
    if agent == 'claude':
        settings = json.loads(argv[argv.index('--settings') + 1])
        allow = settings['permissions']['allow']
        assert ('Bash(deepgym qa envs/* --mode local)' if headless else 'Bash') in allow
        # The source folder is not in a Git repository, so there is no history to read.
        assert not any(rule.startswith(('Bash(git', 'Bash(cd')) for rule in allow)
        assert settings['sandbox']['enabled'] and settings['sandbox']['failIfUnavailable']
        assert not settings['sandbox']['allowUnsandboxedCommands']
    else:
        # Headless only: this command can leave out the user's own config and command rules.
        assert argv[:3] == ['exec', '--json', '--skip-git-repo-check']
        assert argv[3:5] == ['--ignore-user-config', '--ignore-rules']
        # Not a login shell, whose /etc/paths would come before the build's launchers, and no
        # AGENTS.md of a repository around the workspace.
        assert {('-c', 'allow_login_shell=false'), ('-c', 'project_root_markers=[]')} <= set(
            pairwise(argv)
        )
        assert 'permissions.deepgym_build.network={enabled = false}' in argv
        assert '--sandbox' not in argv and not any('network_access' in arg for arg in argv)
    assert '--mode local' in argv[-1]
    if headless:
        (trace,) = read_held_traces(tmp_path / 'console.db').traces
        assert trace.trace_id in out and trace.result is None
        assert trace.initial_observation.metadata == {
            'source': str(source),
            'workspace': str(workspace),
        }
        events = [e['type'] for e in trace.steps[0].action.events]
        assert events == (['message'] if kind == 'crash' else ['message', 'result'])
    else:
        assert not (tmp_path / 'console.db').exists()
    # The build's own record says the same, for the DeepGym UI.
    (record,) = load_builds(builds_dir)
    assert (record.agent, record.headless, record.mode) == (agent, headless, 'local')
    assert (record.source, record.workspace) == (str(source), str(workspace))
    assert record.exit_code == code and record.finished_at >= record.started_at
    session = read_events(builds_dir, record.id)
    assert session == (list(trace.steps[0].action.events) if headless else [])
    assert record.trace_id == (trace.trace_id if headless else None)
    if kind in ('crash', 'empty', 'two_gyms'):
        said = {
            'crash': 'exited with code 17. QA did not run.',
            'empty': f'The session ended and left no gym in {workspace}/envs.',
            'two_gyms': 'left 2 gyms',
        }
        assert said[kind] in err and not (tmp_path / 'qa').exists()
        # Only a CLI that fails is an error. An agent that ends by itself says why.
        assert record.status == ('agent_crashed' if kind == 'crash' else 'agent_stopped')
        assert (f'Error: {record.error}' in err) == (kind == 'crash') and record.error in err
        assert record.gym is None and record.report is None
        again = shlex.join(['deepgym', 'build', str(source), '--agent', agent])
        check = f'choose one of them and run deepgym qa {workspace}/envs/NAME --mutants'
        last = {
            'crash': f'Next: {again} ',
            'empty': f'Then: {again} ',
            'two_gyms': f'Next: {check} ',
        }
        assert err.splitlines()[-1].startswith(last[kind])
        return
    (delivered,) = tmp_path.glob('output-gym-*')  # QA ran on the copy beside the workspace.
    gym = delivered / 'envs' / 'pass_at_k'
    assert record.status == {0: 'gate_passed', 1: 'gate_failed', 2: 'gate_inconclusive'}[code]
    assert (record.gym, record.gym_path) == ('pass_at_k', str(gym))
    assert record.environment_sha256 == environment_sha256(load_environment_dir(gym))
    # Saved as a folder's report, by the gym the gate tested; the record keeps no local path.
    (saved,) = (tmp_path / 'qa').glob('pass_at_k-*.json')
    report = json.loads(saved.read_text())
    tested = record.report.model_copy(update={'folder': str(gym.resolve())})
    assert tested.model_dump(mode='json') == report
    assert f'Gym: {delivered / "envs" / "pass_at_k"}' in out
    verdict, *following = out[out.rindex('\nGate ') + 1 :].splitlines()
    assert verdict.startswith(f'Gate {["passed", "failed", "inconclusive"][code]}: pass_at_k')
    first, *more = following  # Before the grader is read here, there is nothing to run yet.
    assert first.startswith('Next') and all(str(gym) in line for line in more or [first])
    assert report['status'] == {0: 'pass', 1: 'fail', 2: 'inconclusive'}[code], out
    checks = {c['name']: c for c in report['checks']}
    assert checks['reference_passes']['passed'] and checks['empty_fails']['passed']
    assert ('Set aside: first_try: It has [REDACTED].\n' in out) == (kind == 'set_aside')
    if kind == 'good':
        assert checks['controls']['passed'] and '1 must_zero' in checks['controls']['details']
    if kind == 'bad':
        assert 'must_zero/single_draw.diff' in checks['controls']['details']
        assert 'score 0.50' in checks['controls']['details']
    if kind == 'missing_shortcut':
        assert checks['controls']['status'] == 'inconclusive'
        assert 'no controls/must_zero ran' in checks['controls']['details']
    if kind == 'missing_source':
        assert 'SOURCE.md' in checks['build_evidence']['details']


def test_build_dot_creates_a_sibling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from deepgym.factory.builder import _source
    from deepgym.factory.builder_workspace import new_workspace

    source = tmp_path / 'repo'
    source.mkdir()
    monkeypatch.chdir(source)
    assert new_workspace(_source('.'), None).parent == source.parent
    with pytest.raises(ValueError, match='--out must be outside'):
        new_workspace(str(source), source / 'child')
    with pytest.raises(ValueError, match='--out.*new, writable directory'):
        new_workspace(str(source), tmp_path)
    with pytest.raises(ValueError, match='source.*existing file'):
        _source('missing')


@pytest.mark.parametrize(
    'url',
    [
        'http://*/x',
        'https://*.github.com/x',
        'https://user:token@github.com/x',
        'https://user@github.com/x',
        'http://127.1/x',
        'http://0x7f000001/x',
        'http://2130706433/x',
        'http://[fe80::1%25en0]/x',
        'https://github.com./x',
        'https://-github.com/x',
        'https://git_hub.com/x',
    ],
)
def test_source_host_must_be_one_real_host(url: str) -> None:
    from deepgym.factory.builder import _source

    with pytest.raises(ValueError, match='host name or IP address'):
        _source(url)


def test_remote_source_scopes_network_and_commands_to_its_host() -> None:
    from deepgym.factory.builder import _source
    from deepgym.factory.builder_git import DENIED, git_prefix
    from deepgym.factory.builder_sandbox import sandbox_args

    for url in ('http://127.0.0.1:8000/x', 'http://[::1]/x', 'https://localhost/x'):
        assert _source(url) == url
    source = _source('https://GitHub.com/DeepGym/deepgym/commit/3a5f086e')
    home = Path('/builds/0/home')
    claude = sandbox_args('claude', source, 'docker', None, True, home, (), (), workspace=home)
    settings = json.loads(claude[claude.index('--settings') + 1])
    rules = settings['permissions']['allow']
    # The agent clones the remote itself, so it may cd into that clone to run git there.
    assert 'Bash(cd *)' in rules and f'Bash({git_prefix(None)} rev-parse *)' in rules
    assert 'Bash(git clone -- https://GitHub.com/*)' in rules
    assert 'Bash(curl -fsSL --proto -all,http,https -- https://GitHub.com/*)' in rules
    assert 'WebFetch(domain:github.com)' in rules
    assert not {'Bash(git clone *)', 'Bash(curl *)'} & set(rules)
    assert settings['sandbox']['network']['allowedDomains'] == ['github.com']
    assert settings['permissions']['deny'] == [
        'Bash(git *--ext-diff*)',
        'Bash(git *--textconv*)',
        'Bash(git *--show-signature*)',
        'Bash(git *--submodule*)',
        'Bash(git *--output*)',
        'Bash(git *%G*)',
    ]
    for rule in rules:  # No allowed rule may itself contain text a deny rule names.
        assert not any(denied in rule for denied in DENIED)
    codex = sandbox_args('codex', source, 'docker', None, True, home, (), (), workspace=home)
    network = 'permissions.deepgym_build.network={enabled = true, mode = "full", '
    assert f'{network}allow_local_binding = false, domains = {{"github.com" = "allow"}}}}' in codex
    filesystem = 'permissions.deepgym_build.filesystem={":root" = "deny", ":minimal" = "read", '
    assert any(arg.startswith(filesystem) for arg in codex)
    assert 'default_permissions="deepgym_build"' in codex and '--sandbox' not in codex


@pytest.mark.parametrize(
    ('patches', 'error', 'status', 'code'),
    [
        (
            {'builder_gate.DeepGym': Mock(side_effect=ModuleNotFoundError(_NO_SDK))},
            _NO_SDK,
            'gate_not_run',
            2,
        ),
        (
            {'builder.gate_build': Mock(side_effect=SandboxDiedError(_OUT_OF_MEMORY))},
            _OUT_OF_MEMORY,
            'gate_failed',
            1,
        ),
        (
            {
                'builder.gate_build': Mock(return_value=a_report('pass')),
                'builder_steps.write_report': Mock(side_effect=OSError(_DISK_FULL)),
            },
            _DISK_FULL,
            'gate_passed',
            2,
        ),
    ],
    ids=[
        'a QA backend that cannot start',
        'a sandbox that the gym stopped',
        'the gate passed but its report cannot be saved',
    ],
)
def test_an_error_after_the_agent_left_its_gym_keeps_what_the_gate_said(
    patches: dict[str, Mock],
    error: str,
    status: str,
    code: int,
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    builds_dir: Path,
) -> None:
    _install('claude', source, 'left_a_gym', tmp_path, monkeypatch)
    for target, stand_in in patches.items():
        monkeypatch.setattr(f'deepgym.factory.{target}', stand_in)
    args = ['deepgym', 'build', str(source), '--agent', 'claude', '--headless', '--mode', 'local']
    monkeypatch.setattr(sys, 'argv', [*args, '--unsafe-local-qa', '--out', str(tmp_path / 'out')])

    with pytest.raises(SystemExit) as exit_info:
        main()

    (record,) = load_builds(builds_dir)
    assert (exit_info.value.code, record.exit_code, record.error) == (code, code, error)
    # A QA backend that never started is no verdict; a gate that reported keeps its verdict.
    assert (record.status, record.gym) == (status, 'pass_at_k')
    if status == 'gate_not_run':
        again = f'deepgym qa {record.gym_path} --mutants --mode local'
        assert capsys.readouterr().err.splitlines()[-1] == f'Next, once that works: {again}'


@pytest.mark.parametrize('kind', ['killed_by_sigint', 'exits_130'])
@pytest.mark.parametrize('headless', [['--headless'], []])
def test_an_agent_ended_by_an_interrupt_stops_the_build(
    kind: str,
    headless: list[str],
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    builds_dir: Path,
) -> None:
    """Ctrl-C in an interactive build reaches only the agent CLI, which has the terminal."""
    _install('claude', source, kind, tmp_path, monkeypatch)
    args = ['deepgym', 'build', str(source), '--agent', 'claude', *headless, '--mode', 'local']
    monkeypatch.setattr(sys, 'argv', [*args, '--unsafe-local-qa', '--out', str(tmp_path / 'out')])

    with pytest.raises(SystemExit) as error:
        main()

    (record,) = load_builds(builds_dir)
    assert error.value.code == 130 and 'Interrupted.' in capsys.readouterr().err
    assert (record.status, record.exit_code, record.error) == ('interrupted', 130, None)
    assert record.gym is None and not (tmp_path / 'qa').exists()
