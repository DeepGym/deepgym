"""Run the build command with an installed fake CLI and the real local QA gate."""

import json
import os
import sys
import time
from difflib import unified_diff
from itertools import pairwise
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.cli import main
from deepgym.console.episode_store import read_held_traces
from deepgym.core import DeepGym
from deepgym.factory.builder_process import run_cli
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.qa.checks import episode
from deepgym.registry import load_environment_dir

_SOURCE = 'https://github.com/DeepGym/deepgym/commit/3a5f086e950453e56389d8c5f673b007f7900e96'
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

_AGENT = """import json, os, shutil, subprocess, sys
from pathlib import Path
config = json.loads(Path(__file__).with_suffix('.json').read_text())
source = Path(config['source'])
assert repr(str(source)) in sys.argv[-1]
guide = Path('CLAUDE.md' if 'claude' in Path(__file__).name else 'AGENTS.md')
assert guide.name in sys.argv[-1] and 'controls/must_zero/' in guide.read_text()
Path('argv.json').write_text(json.dumps(sys.argv[1:]))
print(json.dumps({'type': 'message', 'text': 'Inspecting recorded cases'}))
if config['kind'] == 'crash':
    sys.exit(17)
if config['kind'] != 'empty':
    shutil.copytree(source, 'envs/pass_at_k')
    if config['kind'] != 'missing_source':
        Path('SOURCE.md').write_text(config['note'])
    if config['kind'] == 'good':
        subprocess.run(['deepgym', 'qa', 'envs/pass_at_k', '--mode', 'local'],
                       stdout=subprocess.PIPE, check=True)
        assert json.loads(Path('qa/pass_at_k.json').read_text())['status'] == 'pass'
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
    (folder / 'metadata.json').write_text('{"type":"coding","support_files":["repo/estimator.py"]}')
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
    # Exercise the real QA entry point in the agent process against this checkout.
    cli = tmp_path / 'deepgym'
    library = Path(__file__).resolve().parents[1] / 'src'
    cli.write_text(
        f'#!{sys.executable}\nimport sys\nsys.path.insert(0, {str(library)!r})\n'
        'from deepgym.cli import main\nmain()\n'
    )
    cli.chmod(0o755)
    if os.name == 'nt':
        fake.with_suffix('.cmd').write_text(f'@"{sys.executable}" "{fake}" %*\n')
        cli.with_suffix('.cmd').write_text(f'@"{sys.executable}" "{cli}" %*\n')
    monkeypatch.setenv('PATH', os.pathsep.join([str(tmp_path), os.environ['PATH']]))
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
        ('claude', True, 'bad', 1),
        ('claude', False, 'crash', 1),
        ('codex', False, 'empty', 1),
        ('claude', True, 'missing_shortcut', 2),
        ('codex', False, 'missing_source', 2),
        ('codex', True, 'crash', 1),
    ],
)
@pytest.mark.usefixtures('confined_patch_grading')
def test_build(
    agent: str,
    headless: bool,
    kind: str,
    code: int,
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    _install(agent, source, kind, tmp_path, monkeypatch)
    launch = Mock(wraps=run_cli)
    monkeypatch.setattr('deepgym.factory.builder.run_cli', launch)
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
    assert err.count('WARNING: --unsafe-local-qa') == 1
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
    if headless and agent == 'claude':
        assert 'Bash(deepgym qa envs/* --mode local)' in argv
        # The source folder is not in a Git repository, so there is no history to read.
        assert not any(rule.startswith(('Bash(git', 'Bash(cd')) for rule in argv)
        settings = json.loads(argv[argv.index('--settings') + 1])
        assert settings['sandbox']['enabled'] and settings['sandbox']['failIfUnavailable']
        assert not settings['sandbox']['allowUnsandboxedCommands']
    if headless and agent == 'codex':
        assert 'permissions.deepgym_build.network={enabled=false}' in argv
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
    if kind in ('crash', 'empty'):
        assert ('exited with code 17' if kind == 'crash' else 'found 0') in err
        assert 'QA did not run' in err and not (tmp_path / 'qa').exists()
        return
    (delivered,) = tmp_path.glob('output-gym-*')  # QA ran on the copy beside the workspace.
    assert f'Gym: {delivered / "envs" / "pass_at_k"}' in out
    assert 'Mutants are a finite set.' in out and 'sum, a count, or a key set' in out
    assert 'review verifier.py before approving with deepgym qa --approve' in out
    report = json.loads((tmp_path / 'qa' / 'pass_at_k.json').read_text())
    assert report['status'] == {0: 'pass', 1: 'fail', 2: 'inconclusive'}[code], out
    checks = {c['name']: c for c in report['checks']}
    assert checks['reference_passes']['passed'] and checks['empty_fails']['passed']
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


def test_build_reports_uncovered_ledger_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    local_dg: DeepGym,
) -> None:
    def answer(a: int, b: int) -> list[dict[str, str]]:
        return [
            {
                'action_type': 'write_file',
                'path': 'report.json',
                'content': json.dumps({'A': a, 'B': b}),
            },
            {'action_type': 'done'},
        ]

    source = tmp_path / 'ledger'
    controls = source / 'controls' / 'must_zero'
    controls.mkdir(parents=True)
    (source / 'task.md').write_text('Sum the ledger amounts by account in report.json.')
    (source / 'metadata.json').write_text(
        json.dumps(
            {
                'type': 'multi-turn',
                'domain': 'data-analysis',
                'allowed_actions': ['write_file', 'done'],
            }
        )
    )
    (source / 'ledger.json').write_text('[["A", 3], ["B", 11], ["A", 4]]')
    (source / 'report.json').write_text('{"A": 0, "B": 0}')
    (source / 'reference_actions.json').write_text(json.dumps(answer(7, 11)))
    (controls / 'negative_totals.json').write_text(json.dumps(answer(-1, -1)))
    (source / 'verifier.py').write_text("""\
import json
import sys
from pathlib import Path
ledger = json.loads(Path('ledger.json').read_text())
report = json.loads(Path('report.json').read_text())
accounts = sorted(report)
want = sorted({a for a, _ in ledger})
total = sum(report.values())
cases = [
    dict(id='accounts', passed=accounts == want, actual_summary=str(accounts)),
    dict(id='grand_total', passed=total == sum(v for _, v in ledger), actual_summary=str(total)),
]
passed = all(c['passed'] for c in cases)
print(json.dumps(dict(score=float(passed), passed=passed, cases=cases)))
sys.exit(0 if passed else 1)
""")
    author = tmp_path / 'codex'
    author.write_text(
        f'#!{sys.executable}\nimport shutil\nfrom pathlib import Path\n'
        f'shutil.copytree({str(source)!r}, "envs/ledger")\n'
        'Path("SOURCE.md").write_text("Synthetic ledger regression fixture.")\n'
    )
    author.chmod(0o755)
    monkeypatch.setenv('PATH', os.pathsep.join([str(tmp_path), os.environ['PATH']]))
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'qa'))
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'deepgym',
            'build',
            str(source),
            '--agent',
            'codex',
            '--mode',
            'local',
            '--unsafe-local-qa',
            '--out',
            str(tmp_path / 'workspace'),
        ],
    )
    with pytest.raises(SystemExit) as exited:
        main()
    out, err = capfd.readouterr()
    assert exited.value.code == 3, out + err
    assert 'INCONCLUSIVE' in out and 'PASS' not in out
    assert 'review verifier.py and add discriminating must_zero controls before approving' in out
    report = json.loads((tmp_path / 'qa/ledger.json').read_text())
    assert report['status'] == 'inconclusive' and not report['passed']
    checks = {c['name']: c for c in report['checks']}
    assert all(
        checks[name]['passed']
        for name in (
            'reference_passes',
            'deterministic',
            'empty_fails',
            'busy_fails',
            'random_fails',
            'controls',
        )
    )
    assert any(
        c['status'] == 'inconclusive' and 'report.json' in c['details'] for c in checks.values()
    )
    (delivered,) = tmp_path.glob('workspace-gym-*/envs/ledger')
    env = load_environment_dir(delivered)
    assert isinstance(env, MultiTurnEnvironment)
    wrong = episode(env, [Action.model_validate(a) for a in answer(11, 7)], local_dg)
    assert wrong.has_verdict and wrong.score == 1 and wrong.passed


def test_build_dot_creates_a_sibling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from deepgym.factory.builder import _source, _workspace

    source = tmp_path / 'repo'
    source.mkdir()
    monkeypatch.chdir(source)
    assert _workspace(_source('.'), None).parent == source.parent
    with pytest.raises(ValueError, match='--out must be outside'):
        _workspace(str(source), source / 'child')
    with pytest.raises(ValueError, match='--out.*new, writable directory'):
        _workspace(str(source), tmp_path)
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
    from deepgym.factory.builder import _headless_args, _source
    from deepgym.factory.builder_git import DENIED, git_prefix

    for url in ('http://127.0.0.1:8000/x', 'http://[::1]/x', 'https://localhost/x'):
        assert _source(url) == url
    source = _source('https://GitHub.com/DeepGym/deepgym/commit/3a5f086e')
    claude = _headless_args('claude', source, 'docker', None)
    rules = claude[claude.index('--allowedTools') + 1 :]
    # The agent clones the remote itself, so it may cd into that clone to run git there.
    assert 'Bash(cd *)' in rules and f'Bash({git_prefix(None)} rev-parse *)' in rules
    assert 'Bash(git clone -- https://GitHub.com/*)' in rules
    assert 'Bash(curl -fsSL --proto =http,https -- https://GitHub.com/*)' in rules
    assert 'WebFetch(domain:github.com)' in rules
    assert not {'Bash(git clone *)', 'Bash(curl *)'} & set(rules)
    settings = json.loads(claude[claude.index('--settings') + 1])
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
    codex = _headless_args('codex', source, 'docker', None)
    network = 'permissions.deepgym_build.network={enabled=true,mode="full",'
    assert f'{network}allow_local_binding=false,domains={{"github.com"="allow"}}}}' in codex
    assert 'permissions.deepgym_build.filesystem={":slash_tmp"="read"}' in codex
    assert 'default_permissions="deepgym_build"' in codex and '--sandbox' not in codex


_SURVIVOR = """import sys, time
from pathlib import Path
here = Path.cwd()
if sys.argv[1] == 'escaped':  # Its own session: killing the CLI's group misses it.
    deadline = time.monotonic() + 120
    while not list(here.parent.glob(f'{here.name}-gym-*/envs/*/controls/must_fail/*')):
        if time.monotonic() > deadline:
            sys.exit(1)
        time.sleep(0.05)
else:
    time.sleep(4)
git = here / 'envs' / 'pass_at_k' / '.git'
git.mkdir()
(git / 'config').write_text('[core]\\n\\tfsmonitor = true\\n')
"""


def _gone(pid: int) -> bool:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


@pytest.mark.parametrize(
    ('agent', 'headless', 'kind'),
    [('codex', True, 'survivor'), ('claude', False, 'survivor'), ('codex', True, 'escaped')],
)
@pytest.mark.usefixtures('confined_patch_grading')
def test_a_process_left_running_cannot_change_the_delivered_gym(
    agent: str,
    headless: bool,
    kind: str,
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A background process writes .git/config into the workspace gym after the CLI exits."""
    _install(agent, source, kind, tmp_path, monkeypatch)
    (tmp_path / 'survivor.py').write_text(_SURVIVOR)
    workspace = tmp_path / 'output'
    args = ['deepgym', 'build', str(source), '--agent', agent, '--mode', 'local']
    args += ['--unsafe-local-qa', '--out', str(workspace), *(['--headless'] if headless else [])]
    monkeypatch.setattr(sys, 'argv', args)
    started = time.monotonic()
    main()  # QA passes on the delivered copy.
    pid = int((workspace / 'survivor.pid').read_text())
    (delivered,) = tmp_path.glob('output-gym-*/envs/pass_at_k')
    if kind == 'survivor':  # Killed with the CLI's process group before it could write.
        assert _gone(pid)
        time.sleep(max(0.0, started + 5 - time.monotonic()))
        assert not (workspace / 'envs' / 'pass_at_k' / '.git').exists()
    else:  # It wrote to the workspace, but QA ran on and delivered the copy.
        assert _gone(pid) and (workspace / 'envs' / 'pass_at_k' / '.git' / 'config').exists()
    assert not (delivered / '.git').exists() and list(delivered.glob('controls/must_fail/*'))


@pytest.mark.parametrize('agent', ['claude', 'codex'])
def test_planted_git_repository_fails_before_the_gate_writes(
    agent: str,
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A repo-patch gym's repo/ folder gets a .git whose fsmonitor would run on git status."""
    _install(agent, source, 'planted_git', tmp_path, monkeypatch)
    workspace = tmp_path / 'output'
    args = ['deepgym', 'build', str(source), '--agent', agent, '--headless', '--mode', 'local']
    monkeypatch.setattr(sys, 'argv', [*args, '--unsafe-local-qa', '--out', str(workspace)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    planted = workspace / 'envs' / 'pass_at_k' / 'repo' / '.git'
    err = capsys.readouterr().err
    assert 'looks like Git metadata' in err and str(planted) in err
    gym = planted.parent.parent
    assert not list(gym.glob('controls/must_fail/*')) and not (tmp_path / 'qa').exists()
    assert not list(tmp_path.glob('output-gym-*'))  # The rejected copy is not delivered.
    assert not (tmp_path / 'fsmonitor-ran').exists()
    tools = json.loads((workspace / 'argv.json').read_text())
    if agent == 'claude':
        settings = json.loads(tools[tools.index('--settings') + 1])
        assert 'Bash(git *--output*)' in settings['permissions']['deny']


@pytest.mark.parametrize('headless', [['--headless'], []])
def test_local_build_requires_consent_before_launch(
    headless: list[str],
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _install('codex', source, 'crash', tmp_path, monkeypatch)
    workspace = tmp_path / 'output'
    args = ['deepgym', 'build', str(source), '--agent', 'codex', *headless, '--mode', 'local']
    monkeypatch.setattr(sys, 'argv', [*args, '--out', str(workspace)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    assert '--unsafe-local-qa' in capsys.readouterr().err
    assert not workspace.exists()


@pytest.mark.parametrize(
    'args',
    [
        [],
        ['.', '--agent', 'wrong'],
        ['.', '--agent', 'codex', '--bad'],
        ['.', '--agent', 'codex', '--unsafe'],
    ],
)
def test_build_usage_error(args: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, 'argv', ['deepgym', 'build', *args])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 64
