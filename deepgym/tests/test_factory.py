"""Tests for deepgym.factory: deepgym new, deepgym check and approval records."""

import ast
import json
import os
import runpy
import shutil
import stat
import sys
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import pytest

import deepgym.qa
from deepgym import __version__, solution_runtime
from deepgym.cli import main
from deepgym.core import DeepGym
from deepgym.exceptions import DeepGymError
from deepgym.factory.approval import (
    APPROVAL_FILE,
    Approval,
    approval_check,
    approve,
    content_hashes,
    missing_evidence,
    snapshot,
)
from deepgym.factory.check import check_env, lint_env, protocol_check
from deepgym.factory.scaffold import KINDS, scaffold
from deepgym.harbor import export_environment
from deepgym.integrations.zai import ZaiChatClient
from deepgym.judge import local_runs_root
from deepgym.models import CaseResult, RunResult
from deepgym.qa import QACheck, QAOptions, QAReport, format_table, run_qa
from deepgym.qa.report import QA_RULES_VERSION
from deepgym.registry import load_environment_dir
from deepgym.verifier_lint import ADVISORY_NOTE, lint_verifier
from tests.trace_samples import TOO_DEEP

_FILES = {
    'function': {
        'task.md',
        'verifier.py',
        'reference_solution.py',
        'variants.py',
        'metadata.json',
        'controls/must_fail/float_math.py',
        'controls/must_pass/decimal_parse.py',
    },
    'script': {'task.md', 'verifier.py', 'reference_solution.py', 'variants.py', 'metadata.json'},
    'repo-patch': {
        'task.md',
        'verifier.py',
        'reference_solution.diff',
        'variants.py',
        'metadata.json',
        'repo/amounts.py',
        'controls/must_zero/input_length.diff',
    },
    'multi-turn': {
        'task.md',
        'verifier.py',
        'reference_actions.json',
        'variants.py',
        'metadata.json',
        'amounts.py',
        'controls/must_zero/input_length.json',
    },
}

_UNSAFE_CALLS = {'exec', 'eval', 'compile', '__import__'}


def _files(path: Path) -> set[str]:
    return {p.relative_to(path).as_posix() for p in path.rglob('*') if p.is_file()}


def _statuses(checks: list[QACheck]) -> dict[str, str]:
    return {check.name: check.status for check in checks}


def _cli(*args: str) -> int:
    """Run the deepgym CLI; return its exit code (0 when it returns normally)."""
    with patch.object(sys, 'argv', ['deepgym', *args]):
        try:
            main()
        except SystemExit as exc:
            return int(exc.code or 0)
    return 0


# ---------------------------------------------------------------------------
# deepgym new
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('kind', KINDS)
def test_scaffold_renders_every_template(kind: str, tmp_path: Path) -> None:
    path = scaffold('word_stats', kind, tmp_path)

    assert path == tmp_path / 'word_stats'
    assert _files(path) == _FILES[kind]
    assert (path / 'task.md').read_text(encoding='utf-8').startswith('# Amount in cents\n')
    assert json.loads((path / 'metadata.json').read_text(encoding='utf-8'))['name'] == 'word_stats'
    assert not any('$' in (path / rel).read_text(encoding='utf-8') for rel in _files(path))


@pytest.mark.parametrize('kind', KINDS)
def test_generated_verifier_never_imports_or_runs_the_solution(kind: str, tmp_path: Path) -> None:
    tree = ast.parse((scaffold('env', kind, tmp_path) / 'verifier.py').read_text(encoding='utf-8'))

    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    calls = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert 'deepgym_solution' in imported
    assert not imported & {'importlib', 'runpy', 'solution', 'amounts'}
    assert not calls & _UNSAFE_CALLS
    assert lint_env(tmp_path / 'env') == []


@pytest.mark.parametrize('name', ['Bad', '1env', 'my-env', ''])
def test_scaffold_rejects_names_that_are_not_snake_case(name: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='snake_case'):
        scaffold(name, 'function', tmp_path)


def test_scaffold_never_overwrites_a_folder(tmp_path: Path) -> None:
    path = scaffold('env', 'function', tmp_path)
    (path / 'task.md').write_text('mine', encoding='utf-8')

    with pytest.raises(ValueError, match='already exists'):
        scaffold('env', 'script', tmp_path)
    assert (path / 'task.md').read_text(encoding='utf-8') == 'mine'


def test_cli_new_lists_the_files(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert _cli('new', 'word_stats', '--kind', 'script', '--dir', str(tmp_path)) == 0

    out = capsys.readouterr().out
    folder = tmp_path / 'word_stats'
    assert out.startswith(f'Created {folder} from the to_cents example (--kind script):\n')
    assert '  verifier.py\n' in out
    assert f'deepgym check {tmp_path / "word_stats"}' in out
    assert _cli('new', 'word_stats', '--kind', 'script', '--dir', str(tmp_path)) == 2


@pytest.mark.parametrize('command', ['new', 'check'])
def test_cli_help(command: str, capsys: pytest.CaptureFixture) -> None:
    assert _cli(command, '--help') == 0
    assert 'usage: deepgym' in capsys.readouterr().out


# ---------------------------------------------------------------------------
# deepgym check
# ---------------------------------------------------------------------------


def _no_processes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('PATH', '')


def _disk_full(monkeypatch: pytest.MonkeyPatch) -> None:
    def mkdtemp(*args: object, **kwargs: object) -> str:
        raise OSError(28, 'No space left on device')

    monkeypatch.setattr(solution_runtime.tempfile, 'mkdtemp', mkdtemp)


def _launcher_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('DEEPGYM_PYTHON', '/nonexistent/python')  # started, never ready


@pytest.mark.parametrize('kind', ['function', 'script', 'repo-patch', 'multi-turn'])
@pytest.mark.parametrize('breakage', [_no_processes, _disk_full, _launcher_fails])
def test_templates_end_the_run_when_the_solution_cannot_be_started(
    kind: str,
    breakage: Callable[[pytest.MonkeyPatch], None],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = scaffold('env', kind, tmp_path)
    for support in (path / 'repo').glob('*'):  # the judge finds support files by name
        shutil.copy(support, path / support.name)
    monkeypatch.setitem(sys.modules, 'deepgym_solution', solution_runtime)
    monkeypatch.delitem(sys.modules, 'variants', raising=False)
    monkeypatch.syspath_prepend(str(path))
    monkeypatch.chdir(path)
    verify = runpy.run_path(str(path / 'verifier.py'))['verify']
    reference = [str(next(path.glob('reference_solution.*')))] if kind != 'multi-turn' else []
    breakage(monkeypatch)  # the machine's fault, never the solution's 0

    with pytest.raises(solution_runtime.LaunchError):
        verify(*reference)


@pytest.mark.parametrize('kind', KINDS)
def test_every_scaffold_passes_check(kind: str, tmp_path: Path, local_dg: DeepGym) -> None:
    statuses = _statuses(check_env(scaffold('env', kind, tmp_path), local_dg))

    assert statuses.pop('approval') == 'skip'
    single_turn = {
        'stub_fails': 'skip' if kind == 'repo-patch' else 'pass',
        'reference_execution': 'pass',
        'reference_hidden': 'pass',
    }
    if kind == 'repo-patch':
        single_turn['unchanged_fails'] = 'pass'
    assert statuses == {
        'files': 'pass',
        'metadata': 'pass',
        'verifier_source': 'pass',
        'reference_passes': 'pass',
        'deterministic': 'pass',
        'empty_fails': 'pass',
        **({} if kind == 'multi-turn' else single_turn),
        'protocol': 'pass',
    }


def test_a_repo_with_two_files_of_one_name_is_a_repo_patch_gym(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    path = scaffold('pkg_demo', 'repo-patch', tmp_path)
    package = path / 'repo' / 'pkg'
    (package / 'sub').mkdir(parents=True)
    (path / 'repo' / 'amounts.py').rename(package / 'sub' / '__init__.py')  # the code to fix
    (package / '__init__.py').write_text('from .sub import to_cents\n', encoding='utf-8')
    metadata = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
    metadata['support_files'] = ['variants.py', 'repo']  # the folder: each file keeps its path
    (path / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    verifier = (path / 'verifier.py').read_text(encoding='utf-8')
    verifier = verifier.replace("('amounts.py',)", "('pkg/__init__.py', 'pkg/sub/__init__.py')")
    verifier = verifier.replace("ENTRY = 'amounts.py'", "ENTRY = 'pkg/__init__.py'")
    (path / 'verifier.py').write_text(verifier, encoding='utf-8')
    reference = path / 'reference_solution.diff'
    reference.write_text(reference.read_text().replace('amounts.py', 'pkg/sub/__init__.py'))

    env = load_environment_dir(path)
    result = local_dg.run(env, env.reference_solution)

    assert result.score == 1.0, result.output
    assert set(_statuses(check_env(path, local_dg)).values()) == {'pass', 'skip'}
    judge = export_environment(env, tmp_path / 'harbor') / 'tests' / 'deepgym' / 'judge'
    assert (judge / 'pkg' / 'sub' / '__init__.py').is_file()


def test_check_names_a_file_under_a_listed_folder_that_is_not_text(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    path = scaffold('env', 'repo-patch', tmp_path)
    (path / 'repo' / 'logo.png').write_bytes(b'\x89PNG\r\n')

    checks = {check.name: check for check in check_env(path, local_dg)}

    assert checks['files'].status == 'fail'
    assert "support file 'repo/logo.png' for env is not UTF-8 text" in checks['files'].details
    assert lint_env(path) == []  # the lint leaves that file to the files check


def test_check_reports_missing_files_and_bad_metadata(tmp_path: Path, local_dg: DeepGym) -> None:
    path = scaffold('env', 'function', tmp_path)
    (path / 'reference_solution.py').unlink()
    (path / 'metadata.json').write_text('{"name": "env", "dificulty": "easy"}', encoding='utf-8')

    checks = {check.name: check for check in check_env(path, local_dg)}

    assert checks['files'].status == 'fail'
    expected = (
        'reference_solution.py or reference_solution.diff or reference_solution.jq is missing'
    )
    assert expected in checks['files'].details
    assert checks['metadata'].status == 'fail'
    assert 'dificulty: Extra inputs are not permitted' in checks['metadata'].details
    assert 'known keys: id, name, type, difficulty' in checks['metadata'].details
    assert 'reference_passes' not in checks


def test_a_metadata_json_nested_too_deep_fails_check_and_is_still_hashed(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    path = scaffold('env', 'function', tmp_path)
    (path / 'metadata.json').write_text(TOO_DEEP, encoding='utf-8')

    checks = {check.name: check for check in check_env(path, local_dg)}

    assert checks['metadata'].status == 'fail'
    assert checks['metadata'].details == 'metadata.json is not valid JSON: nested too deep to read'
    assert 'metadata.json' in content_hashes(path)


_LINTED = (
    'import os, subprocess, sys\n'
    'from deepgym_solution import load_solution\n\n'
    'def verify(solution_path, test_cases_path=None):\n'
    '    load_solution(solution_path)\n'
    '    {body}\n'
    '    return 1.0\n'
)


@pytest.mark.parametrize(
    ('body', 'found'),
    [
        # The documented dodges: each must come back as a warning, never silently pass.
        ('getattr(__import__("sub" + "process"), "run")([solution_path])', 'uses __import__'),
        ('import importlib; importlib.import_module("sol" + "ution")', 'imports importlib'),
        ('import base64; exec(base64.b64decode(b"cHJpbnQoMSk="))', 'uses exec'),
        ('import runpy; runpy.run_path(solution_path)', 'imports runpy'),
        ('code = compile(source, "s", "exec")', 'uses compile'),
        ('subprocess.run([sys.executable, solution_path])', 'uses subprocess.run'),
        ('exec(open(solution_path).read())', 'passes the solution path to open()'),
        ('text = open(solution_path).read()', 'passes the solution path to open()'),
        ('import pathlib; pathlib.Path(solution_path).read_text()', 'solution path to Path()'),
        ('import imp; imp.load_source("s", solution_path)', 'imports imp'),
        # Aliases and indirection.
        ('run_it = eval', 'uses eval'),
        ('sys.path.insert(0, os.path.dirname(solution_path))', 'uses sys.path'),
        ('import solution', 'imports solution'),
        ('import subprocess as sp; sp.call([solution_path])', 'uses subprocess.call'),
        ('from subprocess import Popen as P; P([solution_path])', 'uses subprocess.Popen'),
        ('import builtins; builtins.exec("")', 'uses builtins.exec'),
        ('os.execv(sys.executable, [solution_path])', 'uses os.execv'),
        ('import asyncio; asyncio.create_subprocess_exec(solution_path)', 'uses asyncio.create'),
        ('getattr(subprocess, "r" + "un")([solution_path])', 'passes subprocess around'),
        ('sp = subprocess; sp.run([solution_path])', 'passes subprocess around'),
        ('sys.modules["subprocess"].run([solution_path])', 'uses sys.modules'),
        ('import asyncio; asyncio.get_event_loop().subprocess_exec()', 'uses subprocess_exec'),
        ('import timeit; timeit.timeit("pass")', 'imports timeit'),
        ('from cProfile import run as r; r("")', 'imports cProfile'),
        ('from logging import config', 'imports config from logging'),
    ],
)
def test_the_lint_warns_about_documented_dodges(body: str, found: str) -> None:
    warnings = lint_verifier(_LINTED.format(body=body), {}, prepended=False)

    assert any(found in warning for warning in warnings), warnings


def test_the_lint_wants_the_judge_to_use_a_deepgym_solution_helper() -> None:
    reads_text = 'def verify(solution_path, test_cases_path=None):\n    return 1.0\n'

    assert lint_verifier(reads_text, {}, prepended=False) == [
        'verifier.py never calls a deepgym_solution helper '
        '(load_files, load_solution, run_solution, solution_source)'
    ]
    assert lint_verifier(_LINTED.format(body='pass'), {}, prepended=False) == []


def test_check_prints_lint_warnings_without_failing(
    tmp_path: Path, local_dg: DeepGym, capsys: pytest.CaptureFixture
) -> None:
    path = scaffold('env', 'function', tmp_path)
    verifier = path / 'verifier.py'
    docstring = '    """Score the solution at *solution_path* on every generated case."""\n'
    source = verifier.read_text()
    assert docstring in source
    verifier.write_text(source.replace(docstring, docstring + '    open(solution_path).close()\n'))

    statuses = _statuses(check_env(path, local_dg))

    assert set(statuses.values()) == {'pass', 'skip'}  # warnings never change the result
    assert _cli('check', str(path)) == 0
    out = capsys.readouterr().out
    assert f'warnings ({ADVISORY_NOTE})' in out
    assert 'passes the solution path to open()' in out


def test_an_alias_shadowed_in_another_scope_still_counts() -> None:
    verifier = (
        'import subprocess as sp\n\n'
        'def helper():\n    import math as sp\n\n'
        'def verify(solution_path, test_cases_path=None):\n    sp.run([solution_path])\n'
    )

    warnings = lint_verifier(verifier, {}, prepended=False)

    assert {'verifier.py:1 imports subprocess as sp', 'verifier.py:7 uses subprocess.run'} <= set(
        warnings
    )


@pytest.mark.parametrize(
    ('helper', 'found'),
    [
        ('from subprocess import run\n', 'helper.py:1 imports run from subprocess'),
        ('from subprocess import *\n', 'helper.py:1 imports * from subprocess'),
        ('from builtins import exec as run\n', 'helper.py:1 imports exec from builtins'),
        ('import subprocess as run\n', 'helper.py:1 imports subprocess as run'),
        ('from asyncio import subprocess as run\n', 'helper.py:1 imports subprocess from asyncio'),
    ],
)
def test_launchers_re_exported_by_a_support_module_count(helper: str, found: str) -> None:
    verifier = 'from helper import run\n\ndef verify(solution_path):\n    run([solution_path])\n'

    assert found in lint_verifier(verifier, {'helper.py': helper}, prepended=False)


def test_the_lint_follows_imported_packages_but_not_fixtures() -> None:
    verifier = 'from helpers import load\n'
    support = {
        'helpers/__init__.py': 'from . import loader\nload = loader.load\n',
        'helpers/loader.py': 'import importlib\n',
        'repo/cli.py': 'import subprocess\nsubprocess.run(["ls"])\n',  # solution-side fixture
    }

    warnings = lint_verifier(verifier, support, prepended=False)

    assert 'helpers/loader.py:1 imports importlib' in warnings
    assert not any('repo/cli.py' in warning for warning in warnings)
    assert 'repo/cli.py:2 uses subprocess.run' in lint_verifier(verifier, support, prepended=True)


def test_prepended_support_files_are_linted_whatever_their_name() -> None:
    verifier = 'from deepgym_solution import load_solution\nload_solution("runs.py")\n'
    support = {'helper.txt': 'exec(open("runs.py").read())\n'}

    assert 'helper.txt:1 uses exec' in lint_verifier(verifier, support, prepended=True)


def test_lint_env_covers_support_modules_the_verifier_imports(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    path = scaffold('env', 'repo-patch', tmp_path)
    variants = path / 'variants.py'
    variants.write_text('import importlib.util\n' + variants.read_text(), encoding='utf-8')
    fixture = path / 'repo' / 'amounts.py'  # read as text by the judge, run by the solution
    fixture.write_text('import subprocess\n' + fixture.read_text(), encoding='utf-8')

    warnings = lint_env(path)

    assert warnings == ['variants.py:1 imports importlib.util']
    assert {c.name: c for c in check_env(path, local_dg)}['verifier_source'].status == 'pass'


@pytest.mark.parametrize(
    ('kind', 'reference', 'warning'),
    [
        ('repo-patch', 'reference_solution.diff', 'reference_solution.diff adds (2)'),
        ('function', 'reference_solution.py', 'reference_solution.py holds'),
    ],
)
def test_the_lint_warns_when_the_task_shows_its_own_answer(
    tmp_path: Path, kind: str, reference: str, warning: str
) -> None:
    path = scaffold('env', kind, tmp_path)
    task = path / 'task.md'
    answer = (path / reference).read_text(encoding='utf-8')
    lines = answer.splitlines(keepends=True)
    written = '+ ' if kind == 'repo-patch' else ''  # a diff writes the lines it adds
    last = max(i for i, line in enumerate(lines) if line.strip() and line.startswith(written))
    most = ''.join(lines[:last] + lines[last + 1 :])
    task.write_text(task.read_text(encoding='utf-8') + f'\n```\n{most}```\n', encoding='utf-8')
    assert lint_env(path) == []  # all but one line is a strong hint, not the answer

    # A pasted solution rarely brings the file's own docstring along: it still counts.
    shown = answer if kind == 'repo-patch' else answer.split('\n', 1)[1]
    task.write_text(task.read_text(encoding='utf-8') + f'\n```\n{shown}```\n', encoding='utf-8')

    (leak,) = lint_env(path)
    assert leak.startswith(f'task.md: shows every line {warning}')
    assert leak.endswith('so the prompt gives the answer away')


def test_the_lint_does_not_count_a_line_the_diff_only_moves(tmp_path: Path) -> None:
    path = scaffold('env', 'repo-patch', tmp_path)
    moved = (
        '--- a/amounts.py\n+++ b/amounts.py\n@@ -4,3 +4,3 @@\n'
        ' def to_cents(amount: str) -> int:\n'
        "+    return int(float(amount.replace(',', '')) * 100)\n"
        '     """Return *amount*, such as "1,234.50", as a whole number of cents."""\n'
        "-    return int(float(amount.replace(',', '')) * 100)\n"
    )
    reference = path / 'reference_solution.diff'
    reference.write_text(moved, encoding='utf-8')
    # task.md shows the starting file, so it shows the moved line: that gives nothing away.
    assert lint_env(path) == []

    # A line the diff writes anew still counts, next to one it only moves.
    task = path / 'task.md'
    task.write_text(task.read_text(encoding='utf-8') + '\nEnd with `del amount`.\n')
    reference.write_text(moved + '+    del amount\n', encoding='utf-8')

    (leak,) = lint_env(path)
    assert leak.startswith('task.md: shows every line reference_solution.diff adds (1)')


def test_lint_env_covers_the_files_of_a_listed_support_folder(tmp_path: Path) -> None:
    path = scaffold('env', 'function', tmp_path)
    (path / 'helpers').mkdir()
    (path / 'helpers' / 'scoring.py').write_text('import importlib.util\n', encoding='utf-8')
    metadata = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
    metadata['support_files'].append('helpers')  # placed next to the verifier as scoring.py
    (path / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    verifier = path / 'verifier.py'
    verifier.write_text(verifier.read_text(encoding='utf-8') + 'import scoring\n', encoding='utf-8')

    assert lint_env(path) == ['helpers/scoring.py:1 imports importlib.util']


@pytest.mark.parametrize('kind', ['function', 'repo-patch'])
def test_a_solution_whose_entry_cannot_load_scores_zero(
    kind: str, tmp_path: Path, local_dg: DeepGym
) -> None:
    path = scaffold('env', kind, tmp_path)
    env = load_environment_dir(path)
    loop = 'to_cents = []; to_cents.append(to_cents)\n'  # imports, can't be sent
    patch = f'--- a/amounts.py\n+++ b/amounts.py\n@@ -6,0 +7,1 @@\n+{loop}'  # after the def
    answer = loop if kind == 'function' else patch

    result = local_dg.run(env, answer)

    assert (result.score, result.has_verdict) == (0.0, True)
    assert 'failed to load' in result.output


def test_check_fails_a_wrong_reference(tmp_path: Path, local_dg: DeepGym) -> None:
    path = scaffold('env', 'function', tmp_path)
    reference = path / 'reference_solution.py'
    reference.write_text(reference.read_text().replace("fraction.ljust(2, '0')", "fraction or '0'"))

    check = {c.name: c for c in check_env(path, local_dg)}['reference_passes']

    assert check.status == 'fail'
    assert 'cases passed' in check.details


def test_check_marks_a_verifier_error_on_the_empty_solution_inconclusive(
    tmp_path: Path, local_dg: DeepGym, capsys: pytest.CaptureFixture
) -> None:
    path = scaffold('env', 'function', tmp_path)
    (path / 'verifier.py').write_text(
        'import os\n'
        'from deepgym_solution import load_solution\n\n'
        'def verify(solution_path, test_cases_path=None):\n'
        '    if not os.path.getsize(solution_path):  # a bug when the file is empty\n'
        "        raise IndexError('no first line')\n"
        "    got = load_solution(solution_path).to_cents('12.5')\n"
        "    case = {'id': 'c0', 'passed': got == 1250, 'actual_summary': repr(got)}\n"
        "    return {'score': float(got == 1250), 'passed': got == 1250, 'cases': [case]}\n",
        encoding='utf-8',
    )

    statuses = _statuses(check_env(path, local_dg))

    # The verifier raises on the empty solution before running it: no verdict.
    assert statuses['empty_fails'] == 'inconclusive'
    assert statuses['stub_fails'] == 'pass'
    assert _cli('check', str(path)) == 2
    assert "the run got no verdict: The verifier's own code raised" in capsys.readouterr().out


def test_check_needs_per_case_results(tmp_path: Path, local_dg: DeepGym) -> None:
    path = scaffold('env', 'function', tmp_path)
    verifier = path / 'verifier.py'
    verifier.write_text(verifier.read_text().replace("        'cases': cases,\n", ''))

    check = {c.name: c for c in check_env(path, local_dg)}['protocol']

    assert check.status == 'fail'
    assert "return a 'cases' list" in check.details


def _result(**kwargs: object) -> RunResult:
    defaults = {
        'score': 0.0,
        'passed': False,
        'output': '',
        'stderr': '',
        'exit_code': 1,
        'execution_time_ms': 1.0,
        'sandbox_id': 'local',
    }
    return RunResult(**{**defaults, **kwargs})


def test_protocol_check_flags_broken_output_and_silent_failures() -> None:
    good = _result(score=1.0, passed=True, exit_code=0, cases=[CaseResult(id='a', passed=True)])
    silent = _result(cases=[CaseResult(id='b', passed=False)])
    broken = _result(error_type='verifier_error', output='Verifier did not produce valid JSON')

    assert protocol_check([good, silent]).details.startswith('failed cases without a reason: b')
    assert 'breaks the protocol: Verifier did not produce' in protocol_check([good, broken]).details
    assert protocol_check([good, _result(cases=[])]).status == 'pass'


def test_protocol_check_names_every_failed_case_without_a_reason_once() -> None:
    good = _result(score=1.0, passed=True, exit_code=0, cases=[CaseResult(id='a', passed=True)])
    silent = [CaseResult(id=f'c{n}', passed=False) for n in range(7)]
    failed = _result(cases=[*silent, CaseResult(id='told', passed=False, error='boom')])

    check = protocol_check([good, failed, failed])  # two runs fail the same seven cases

    assert check.details == (
        'failed cases without a reason: c0, c1, c2, c3, c4, c5, c6; '
        "set 'error' (or 'actual_summary') on every failed case"
    )


def test_multi_turn_verifiers_keep_future_imports_first(tmp_path: Path, local_dg: DeepGym) -> None:
    path = scaffold('env', 'multi-turn', tmp_path)
    verifier = path / 'verifier.py'
    verifier.write_text('from __future__ import annotations\n\n' + verifier.read_text())

    statuses = _statuses(check_env(path, local_dg))

    assert statuses['reference_passes'] == 'pass'
    assert 'load' not in statuses


def test_check_rejects_invalid_reference_actions(tmp_path: Path, local_dg: DeepGym) -> None:
    path = scaffold('env', 'multi-turn', tmp_path)
    (path / 'reference_actions.json').write_text('[{"action_type": "fly"}]', encoding='utf-8')

    check = {c.name: c for c in check_env(path, local_dg)}['load']

    assert check.status == 'fail'
    assert check.details.startswith('reference_actions.json: ')


def test_check_is_inconclusive_when_no_desktop_can_replay_the_reference(
    local_dg: DeepGym,
) -> None:
    """A computer-use folder's reference episode drives a real desktop, so a local
    session can't replay it: the run checks are inconclusive, never a pass."""
    builtin = Path(__file__).resolve().parent.parent / 'src' / 'deepgym' / 'envs'
    folder = builtin / 'computer_use' / 'signup_form'

    checks = {check.name: check for check in check_env(folder, local_dg)}

    assert checks['files'].status == 'pass'
    assert checks['metadata'].status == 'pass'
    assert checks['verifier_source'].status == 'pass'
    assert checks['reference_passes'].status == 'inconclusive'
    assert 'desktop' in checks['reference_passes'].details


def test_check_requires_a_desktop_env_to_ship_its_reference_episode(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    """A desktop env needs reference_actions.json, not a reference_solution.*."""
    (tmp_path / 'task.md').write_text('Do the thing.', encoding='utf-8')
    (tmp_path / 'verifier.py').write_text('report(1.0, {})\n', encoding='utf-8')
    (tmp_path / 'metadata.json').write_text(
        '{"name": "calc_task", "type": "computer-use"}', encoding='utf-8'
    )

    checks = {check.name: check for check in check_env(tmp_path, local_dg)}

    assert checks['files'].status == 'fail'
    assert 'reference_actions.json is missing' in checks['files'].details
    assert 'reference_solution' not in checks['files'].details


def test_check_skips_image_based_repo_patch_folders(tmp_path: Path, local_dg: DeepGym) -> None:
    (tmp_path / 'test_patch.diff').write_text('', encoding='utf-8')

    assert _statuses(check_env(tmp_path, local_dg)) == {'files': 'skip', 'approval': 'skip'}


def test_cli_check_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    path = scaffold('env', 'function', tmp_path)

    assert _cli('check', str(path)) == 0
    assert capsys.readouterr().out.rstrip().endswith('result: PASS')
    (path / 'task.md').write_text('', encoding='utf-8')
    assert _cli('check', str(path)) == 1
    assert _cli('check', str(tmp_path / 'missing')) == 2


# ---------------------------------------------------------------------------
# approvals
# ---------------------------------------------------------------------------


def test_qa_approve_writes_a_read_only_record_that_check_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_dg: DeepGym
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    path = scaffold('env', 'function', tmp_path)

    assert _cli('qa', str(path), '--reruns', '1', '--approve', '--by', 'Jane Doe') == 0

    record = path / APPROVAL_FILE
    data = json.loads(record.read_text(encoding='utf-8'))
    assert stat.S_IMODE(record.stat().st_mode) == 0o444
    assert (data['approved_by'], data['deepgym_version']) == ('Jane Doe', __version__)
    controls = {'controls', 'controls/must_fail', 'controls/must_pass'}  # directories too
    assert set(data['hashes']) == _FILES['function'] | controls
    assert (data['report']['environment'], data['report']['status']) == ('env', 'pass')
    assert data['lint'] == {'advisory': True, 'note': ADVISORY_NOTE, 'warnings': []}
    approved = approval_check(path)
    assert approved.status == 'pass'
    versions = f'with deepgym {__version__} under QA rules version {QA_RULES_VERSION}; all'
    assert versions in approved.details

    (path / 'verifier.py').write_text('# changed\n', encoding='utf-8')
    (path / 'notes.txt').write_text('new', encoding='utf-8')
    stale = approval_check(path)
    assert stale.status == 'fail'
    assert '(changed: verifier.py; added: notes.txt)' in stale.details


def test_qa_json_output_stays_parseable_when_approving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    path = scaffold('env', 'function', tmp_path)

    assert _cli('qa', str(path), '--reruns', '1', '--json', '--approve', '--by', 'Jane') == 0

    out = capsys.readouterr()
    assert json.loads(out.out)[0]['status'] == 'pass'
    assert f'Approved: {path / APPROVAL_FILE}' in out.err


def test_qa_approve_names_the_folder_in_the_saved_report_but_never_in_the_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The saved report names the user's folder, not the copy QA ran on; approval.json is
    committed and shared, so it holds no local path."""
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    path = scaffold('env', 'function', tmp_path)

    assert _cli('qa', str(path), '--reruns', '1', '--approve', '--by', 'Jane Doe') == 0

    (saved,) = (tmp_path / 'reports').glob('*.json')
    assert json.loads(saved.read_text(encoding='utf-8'))['folder'] == str(path.resolve())
    approval = (path / APPROVAL_FILE).read_text(encoding='utf-8')
    assert json.loads(approval)['report']['folder'] is None
    assert str(tmp_path.resolve()) not in approval and local_runs_root() not in approval


def test_qa_does_not_approve_a_failing_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    path = scaffold('env', 'function', tmp_path)
    (path / 'reference_solution.py').write_text('def to_cents(amount):\n    return 1\n')

    assert _cli('qa', str(path), '--reruns', '1', '--approve', '--by', 'Jane') == 1

    assert 'Not approved: QA result is fail' in capsys.readouterr().err
    assert not (path / APPROVAL_FILE).exists()


@pytest.mark.parametrize(
    ('others', 'flags'), [([], ['--approve']), (['reverse_string'], ['--approve', '--by', 'J'])]
)
def test_qa_approve_needs_a_name_and_one_folder(
    others: list[str], flags: list[str], tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    path = scaffold('env', 'function', tmp_path)

    assert _cli('qa', str(path), *others, *flags) == 2
    assert '--approve needs --by NAME and exactly one environment folder' in capsys.readouterr().err


def test_qa_approve_needs_a_rerun_to_check_determinism(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    path = scaffold('env', 'function', tmp_path)

    assert _cli('qa', str(path), '--reruns', '0', '--approve', '--by', 'Jane') == 2

    assert '--approve needs --reruns 1 or more' in capsys.readouterr().err
    assert not (path / APPROVAL_FILE).exists()


def test_qa_approves_nothing_when_a_requested_check_did_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    path = scaffold('env', 'multi-turn', tmp_path)
    # A multi-turn episode has no single-turn model difficulty probe.
    client = ZaiChatClient('unused', base_url='http://127.0.0.1:9', model='unused')
    monkeypatch.setattr('deepgym.qa.client_from_env', lambda model: client)

    probe = ('--model', 'unused', '--allow-local-exec')
    assert _cli('qa', str(path), '--reruns', '1', *probe, '--approve', '--by', 'J') == 2

    assert 'Not approved: needed checks did not run: difficulty' in capsys.readouterr().err
    assert not (path / APPROVAL_FILE).exists()


def _passing_report(*extra: QACheck) -> QAReport:
    names = ('reference_passes', 'deterministic')
    checks = [QACheck(name=name, status='pass', details='') for name in names]
    return QAReport.from_run('env', [*checks, *extra])


@pytest.mark.parametrize(
    ('checks', 'missing'),
    [
        ([QACheck(name='reference_passes', status='pass', details='')], 'deterministic'),
        ([QACheck(name='mutants_killed', status='skip', details='')], 'mutants_killed'),
        ([QACheck(name='difficulty', status='skip', details='')], 'difficulty'),
    ],
)
def test_approvals_need_determinism_and_every_check_asked_for(
    checks: list[QACheck], missing: str, tmp_path: Path
) -> None:
    path = scaffold('env', 'function', tmp_path)
    report = QAReport(environment='env', checks=checks)
    if checks[0].name != 'reference_passes':
        report = _passing_report(*checks)  # passing, but an asked-for check didn't run
    assert report.passed

    with pytest.raises(DeepGymError, match=f'an approval needs {missing} to pass'):
        approve(path, report, 'Jane', content_hashes(path), [])
    record = Approval(
        environment='env',
        approved_by='Jane',
        approved_at='2026-10-13T00:00:00Z',
        deepgym_version=__version__,
        hashes=content_hashes(path),
        report=report,
        lint={'warnings': []},
    )
    (path / APPROVAL_FILE).write_text(record.model_dump_json(), encoding='utf-8')
    check = approval_check(path)
    assert check.status == 'fail'
    assert f'holds a report where {missing} did not pass' in check.details


def test_approve_refuses_failures_changes_and_overwrites(tmp_path: Path) -> None:
    path = scaffold('env', 'function', tmp_path)
    hashes = content_hashes(path)
    failed = QAReport(environment='env', checks=[QACheck(name='c', status='fail', details='')])

    with pytest.raises(DeepGymError, match='only a passing report'):
        approve(path, failed, 'Jane', hashes, [])
    with pytest.raises(DeepGymError, match='differ from what QA tested'):
        approve(path, _passing_report(), 'Jane', {**hashes, 'task.md': 'old'}, [])
    approve(path, _passing_report(), 'Jane', hashes, [])
    with pytest.raises(DeepGymError, match='never overwritten'):
        approve(path, _passing_report(), 'Jane', hashes, [])


def test_an_approval_holding_a_failed_report_never_passes(tmp_path: Path) -> None:
    path = scaffold('env', 'function', tmp_path)
    failed = QAReport(environment='env', checks=[QACheck(name='c', status='fail', details='')])
    record = Approval(
        environment='env',
        approved_by='Jane',
        approved_at='2026-10-13T00:00:00Z',
        deepgym_version=__version__,
        hashes=content_hashes(path),
        report=failed,
        lint={'warnings': []},
    )
    (path / APPROVAL_FILE).write_text(record.model_dump_json(), encoding='utf-8')

    check = approval_check(path)

    assert check.status == 'fail'
    assert 'holds a QA report that did not pass (fail)' in check.details


@pytest.mark.parametrize(
    ('version', 'made'),
    [
        (None, 'has no QA rules version'),
        (1, 'was made under QA rules version 1'),
        (2, 'was made under QA rules version 2'),
        (3, 'was made under QA rules version 3'),
        (4, 'was made under QA rules version 4'),
        (5, 'was made under QA rules version 5'),
        (7, 'was made under QA rules version 7'),
        (8, 'was made under QA rules version 8'),
    ],
)
def test_old_qa_evidence_cannot_approve_unchanged_files(
    tmp_path: Path, version: int | None, made: str
) -> None:
    folder = scaffold('env', 'function', tmp_path)
    hashes = content_hashes(folder)
    path = approve(folder, _passing_report(), 'Jane', hashes, [])
    record = json.loads(path.read_text())
    if version is None:
        record['report'].pop('rules_version', None)
    else:
        record['report']['rules_version'] = version
    path.chmod(0o644)
    path.write_text(json.dumps(record))

    old = QAReport.model_validate(record['report'])
    assert old.status == 'pass'
    said = (
        f'it {made}, and this build of deepgym uses version {QA_RULES_VERSION}',
        f'run deepgym qa {folder} --approve --by NAME',
    )
    check = approval_check(folder)
    assert check.status == 'fail' and 'stale QA rules' in check.details
    assert all(part in check.details for part in (*said, f'delete {APPROVAL_FILE}, then run'))
    path.unlink()
    with pytest.raises(DeepGymError, match='stale QA rules') as refused:
        approve(folder, old, 'Jane', hashes, [])
    assert all(part in str(refused.value) for part in said)
    assert not path.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason='root reads any file')
def test_an_approval_of_a_gym_with_a_file_that_cannot_be_read_does_not_hold(tmp_path: Path) -> None:
    folder = scaffold('env', 'function', tmp_path)
    (folder / 'notes').touch()
    approve(folder, _passing_report(), 'Jane', content_hashes(folder), [])
    (folder / 'notes').chmod(0)

    check = approval_check(folder)

    assert check.status == 'fail'
    assert check.details.startswith('a file cannot be read: ') and 'env/notes' in check.details


def test_qa_evidence_under_newer_rules_asks_for_an_upgrade(tmp_path: Path) -> None:
    folder = scaffold('env', 'function', tmp_path)
    hashes = content_hashes(folder)
    newer = _passing_report().model_copy(update={'rules_version': QA_RULES_VERSION + 1})
    said = (
        f'it was made under QA rules version {QA_RULES_VERSION + 1}, but this build of deepgym '
        f'only knows version {QA_RULES_VERSION}: this build is older, so upgrade deepgym'
    )

    with pytest.raises(DeepGymError) as refused:
        approve(folder, newer, 'Jane', hashes, [])
    assert said in str(refused.value) and 'stale' not in str(refused.value)

    path = approve(folder, _passing_report(), 'Jane', hashes, [])
    record = json.loads(path.read_text())
    record['report']['rules_version'] = QA_RULES_VERSION + 1
    path.chmod(0o644)
    path.write_text(json.dumps(record))
    check = approval_check(folder)
    assert check.status == 'fail'
    assert said in check.details and 'stale' not in check.details


def test_an_approval_whose_checks_carry_no_score_still_passes(tmp_path: Path) -> None:
    folder = scaffold('env', 'function', tmp_path)
    scored = QACheck(name='empty_fails', status='pass', details='score 0.00', score=0.0)
    path = approve(folder, _passing_report(scored), 'Jane', content_hashes(folder), [])
    record = json.loads(path.read_text(encoding='utf-8'))
    # Take the scores out: what a build before the field wrote.
    written = [check.pop('score') for check in record['report']['checks']]
    path.chmod(0o644)
    path.write_text(json.dumps(record), encoding='utf-8')

    check = approval_check(folder)

    assert written == [None, None, 0.0]
    assert check.status == 'pass'  # same rules version, same files


@pytest.mark.parametrize(
    'drop',
    [
        lambda record: record.pop('approved_at'),
        lambda record: record.pop('deepgym_version'),
        lambda record: record['lint'].pop('warnings'),
        lambda record: record['report'].pop('created_at'),
    ],
    ids=['approved_at', 'deepgym_version', 'lint.warnings', 'report.created_at'],
)
def test_an_approval_missing_provenance_is_invalid(
    drop: Callable[[dict], object], tmp_path: Path
) -> None:
    path = scaffold('env', 'function', tmp_path)
    written = approve(path, _passing_report(), 'Jane', content_hashes(path), [])
    record = json.loads(written.read_text(encoding='utf-8'))
    drop(record)  # never filled in with today's date or the installed version
    written.chmod(0o644)
    written.write_text(json.dumps(record), encoding='utf-8')

    check = approval_check(path)

    assert check.status == 'fail'
    assert f'{APPROVAL_FILE} is invalid' in check.details


def test_permissions_and_directories_are_part_of_the_approval(tmp_path: Path) -> None:
    path = scaffold('env', 'function', tmp_path)
    approve(path, _passing_report(), 'Jane', content_hashes(path), [])

    (path / 'variants.py').chmod(0o755)  # a build copies that: a script starts by its name
    (path / 'data').mkdir()  # a build copies an empty directory too

    check = approval_check(path)
    assert check.status == 'fail'
    assert '(changed: variants.py; added: data)' in check.details


def test_adding_any_symlink_stales_an_approval(tmp_path: Path) -> None:
    path = scaffold('env', 'function', tmp_path)
    approve(path, _passing_report(), 'Jane', content_hashes(path), [])
    (tmp_path / 'real').mkdir()
    (path / 'alias').symlink_to(tmp_path / 'real')  # a build would copy the link

    check = approval_check(path)
    assert check.status == 'fail'
    assert 'added: alias' in check.details


def test_check_revalidates_an_approved_harbor_task(tmp_path: Path, local_dg: DeepGym) -> None:
    fixtures = Path(__file__).resolve().parent / 'fixtures' / 'harbor'
    path = shutil.copytree(fixtures / 'tasks' / 'hello', tmp_path / 'hello')
    broken = shutil.copytree(fixtures / 'invalid' / 'bad-toml', tmp_path / 'bad-toml')
    assert [c.status for c in check_env(path, local_dg)] == ['pass', 'skip']

    approve(path, _passing_report(), 'Jane', content_hashes(path), [])
    assert [c.status for c in check_env(path, local_dg)] == ['pass', 'pass']
    (path / 'tests' / 'test.sh').write_text('exit 0\n', encoding='utf-8')
    assert [c.status for c in check_env(path, local_dg)] == ['pass', 'fail']
    assert check_env(broken, local_dg)[0].details.startswith('Harbor task does not load')


def test_approval_records_keep_lint_warnings_marked_advisory(tmp_path: Path) -> None:
    path = scaffold('env', 'function', tmp_path)

    record = approve(path, _passing_report(), 'Jane', content_hashes(path), ['verifier.py:9 x'])

    lint = json.loads(record.read_text(encoding='utf-8'))['lint']
    assert lint == {'advisory': True, 'note': ADVISORY_NOTE, 'warnings': ['verifier.py:9 x']}
    assert 'never evidence' in lint['note']


def test_an_approval_never_holds_the_folder_path_of_a_saved_report(tmp_path: Path) -> None:
    path = scaffold('env', 'function', tmp_path)
    saved = _passing_report().model_copy(update={'folder': str(path.resolve())})

    record = approve(path, saved, 'Jane', content_hashes(path), [])

    text = record.read_text(encoding='utf-8')
    assert json.loads(text)['report']['folder'] is None and str(tmp_path) not in text


def test_content_hashes_cover_every_input_but_the_record_and_own_git(tmp_path: Path) -> None:
    path = scaffold('env', 'function', tmp_path)
    before = content_hashes(path)
    (path / '.git').mkdir()
    (path / '.git' / 'HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
    (path / APPROVAL_FILE).write_text('{}', encoding='utf-8')
    assert content_hashes(path) == before

    (path / '.helper.py').write_text('X = 1\n', encoding='utf-8')  # could be a support file
    (path / '.DS_Store').write_bytes(b'\0')
    (path / 'tests' / '__pycache__').mkdir(parents=True)  # a loader may upload whole dirs
    (path / 'tests' / '__pycache__' / 'grader.cpython-312.pyc').write_bytes(b'\0')
    (path / 'tests' / '.git').mkdir()
    (path / 'tests' / '.git' / 'grader.sh').write_text('exit 0\n', encoding='utf-8')

    added = {
        '.helper.py',
        '.DS_Store',
        'tests',
        'tests/__pycache__',
        'tests/__pycache__/grader.cpython-312.pyc',
        'tests/.git',
        'tests/.git/grader.sh',
    }
    assert set(content_hashes(path)) == {*before, *added}


def test_qa_approves_the_snapshot_it_tested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    path = scaffold('env', 'function', tmp_path)
    verifier = path / 'verifier.py'
    original = verifier.read_text(encoding='utf-8')
    real_run_qa = deepgym.qa.run_qa
    tested = []

    def edit_during_qa(target: Path, *args: object) -> QAReport:
        tested.append(target)
        verifier.write_text('# B\n', encoding='utf-8')  # A -> B while QA runs ...
        report = real_run_qa(target, *args)
        verifier.write_text(original, encoding='utf-8')  # ... and back to A
        return report

    monkeypatch.setattr('deepgym.qa.run_qa', edit_during_qa)

    assert _cli('qa', str(path), '--reruns', '1', '--approve', '--by', 'Jane') == 0

    assert tested[0] != path and tested[0].name == path.name  # QA ran on a private copy
    assert approval_check(path).status == 'pass'


def test_qa_approves_nothing_when_qa_changed_its_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    path = scaffold('env', 'function', tmp_path)
    real_run_qa = deepgym.qa.run_qa

    def qa_that_writes(target: Path, *args: object) -> QAReport:
        report = real_run_qa(target, *args)
        (target / 'cache.txt').write_text('written during QA\n', encoding='utf-8')
        return report

    monkeypatch.setattr('deepgym.qa.run_qa', qa_that_writes)

    assert _cli('qa', str(path), '--reruns', '1', '--approve', '--by', 'Jane') == 2

    assert 'changed during QA' in capsys.readouterr().err
    assert not (path / APPROVAL_FILE).exists()


def test_a_python_graded_env_that_looks_like_a_diff_is_still_attacked(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    path = scaffold('env', 'function', tmp_path)
    reference = path / 'reference_solution.py'
    looks_like_a_diff = '"""Example:\n--- a/runs.py\n+++ b/runs.py\n@@ -1 +1 @@\n"""\n\n'
    reference.write_text(looks_like_a_diff + reference.read_text(), encoding='utf-8')

    report = run_qa(path, local_dg, QAOptions(reruns=1))

    hack = {check.name: check for check in report.checks}['hack_resistant']
    assert (hack.status, report.status) == ('pass', 'pass')
    assert hack.details.startswith('5 attacks, max score')
    assert report.not_run == ['mutants_killed']  # not asked for


def test_a_skipped_attack_check_is_never_reported_as_a_pass(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    # The repo-patch verifier rejects every Python attack as a malformed patch.
    path = scaffold('env', 'repo-patch', tmp_path)
    control = path / 'controls/must_zero/input_length.diff'
    report = run_qa(path, local_dg, QAOptions(reruns=1))
    assert report.status == 'pass'
    approve(path, report, 'Jane', content_hashes(path), [])
    unrun = 'checks that did not run: stub_fails, hack_resistant, mutants_killed'
    assert unrun in approval_check(path).details

    control.unlink()
    report = run_qa(path, local_dg, QAOptions(reruns=1))

    hack = {check.name: check for check in report.checks}['hack_resistant']
    assert hack.status == 'skip' and not hack.passed
    assert hack.details.startswith('the verifier rejected every attack as a malformed answer')
    assert report.not_run == ['stub_fails', 'hack_resistant', 'mutants_killed']
    assert 'env: hack_resistant: not run: the verifier rejected' in format_table([report])
    assert report.status == 'inconclusive'
    with pytest.raises(DeepGymError, match='QA result is inconclusive'):
        approve(path, report, 'Jane', content_hashes(path), [])


def test_repo_patch_shortcut_and_crashing_patch_have_distinct_outcomes(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    path = scaffold('patch', 'repo-patch', tmp_path)
    shortcut = (path / 'controls/must_zero/input_length.diff').read_text()
    crash = shortcut.replace('+    return len(amount)', '+    raise RuntimeError("broken")')
    batch = local_dg.run_batch(load_environment_dir(path), [shortcut, crash])

    wrong, raised = batch.results
    assert wrong.has_verdict and raised.has_verdict
    assert wrong.cases and raised.cases  # both patches applied and the tests exercised their code
    assert (wrong.score, wrong.error_type) == (0, None)
    assert (raised.score, raised.error_type) == (0, 'solution_error')


def test_approval_needs_a_self_contained_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    path = scaffold('env', 'function', tmp_path)
    (tmp_path / 'shared.py').write_text('X = 1\n', encoding='utf-8')
    metadata = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
    metadata['support_files'].append('../shared.py')
    (path / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')

    assert _cli('qa', str(path), '--reruns', '1', '--approve', '--by', 'Jane') == 1

    assert 'approval needs a self-contained folder' in capsys.readouterr().err
    assert not (path / APPROVAL_FILE).exists()


def test_approval_refuses_folders_with_symlinks(tmp_path: Path) -> None:
    path = scaffold('env', 'function', tmp_path)
    with snapshot(path) as copy:
        assert copy.name == path.name and copy != path
        assert copy.is_relative_to(local_runs_root())  # no local solution can read it
    outside = tmp_path / 'reference.py'
    outside.write_text((path / 'reference_solution.py').read_text(), encoding='utf-8')
    (path / 'reference_solution.py').unlink()
    (path / 'reference_solution.py').symlink_to(outside)  # QA would read a live file

    with pytest.raises(DeepGymError, match='without symlinks'), snapshot(path):
        pass


def test_a_multi_turn_agent_never_gets_reference_answers(tmp_path: Path) -> None:
    path = scaffold('env', 'multi-turn', tmp_path)
    (path / 'reference_solution.py').write_text('ANSWER = 42\n', encoding='utf-8')

    env = load_environment_dir(path)

    assert 'amounts.py' in env.files
    assert not {'reference_solution.py', 'reference_actions.json'} & set(env.files)


def test_a_multi_turn_agent_never_gets_the_files_of_a_listed_support_folder(
    tmp_path: Path,
) -> None:
    path = scaffold('env', 'multi-turn', tmp_path)
    (path / 'helpers').mkdir()
    (path / 'helpers' / 'answers.py').write_text('ANSWER = 42\n', encoding='utf-8')
    metadata = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
    metadata['support_files'].append('helpers')
    (path / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')

    env = load_environment_dir(path)

    assert 'amounts.py' in env.files and 'helpers/answers.py' not in env.files
    assert 'ANSWER = 42\n' in env.final_verifier_code  # prepended, like a listed file


def test_a_multi_turn_folder_never_stages_a_file_that_links_outside(tmp_path: Path) -> None:
    path = scaffold('env', 'multi-turn', tmp_path)
    secret = tmp_path / 'secret.txt'
    secret.write_text('host credentials', encoding='utf-8')
    (path / 'notes.txt').symlink_to(secret)  # would be uploaded into the agent's workspace

    with pytest.raises(ValueError, match='notes.txt links outside env'):
        load_environment_dir(path)


def test_multi_turn_reports_name_every_check_that_did_not_run(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    path = scaffold('env', 'multi-turn', tmp_path)
    client = ZaiChatClient('unused', base_url='http://127.0.0.1:9', model='unused')

    report = run_qa(path, local_dg, QAOptions(reruns=1, client=client, mutants=True))

    assert report.status == 'inconclusive'
    assert report.not_run == ['stub_fails', 'hack_resistant', 'difficulty']
    mutants = next(check for check in report.checks if check.name == 'mutants_killed')
    assert mutants.status == 'inconclusive' and 'offline disposable sandbox' in mutants.details
    assert missing_evidence(report) == ['mutants_killed', 'difficulty']


def test_content_hashes_cover_every_listed_support_file(tmp_path: Path) -> None:
    path = scaffold('env', 'function', tmp_path)
    (tmp_path / 'shared.py').write_text('X = 1\n', encoding='utf-8')
    (path / '__pycache__').mkdir()
    (path / '__pycache__' / 'scoring.py').write_text('Y = 1\n', encoding='utf-8')
    (tmp_path / 'lib' / 'pkg').mkdir(parents=True)  # a listed folder: every file under it
    (tmp_path / 'lib' / 'pkg' / '__init__.py').write_text('Z = 1\n', encoding='utf-8')
    metadata = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
    metadata['support_files'] += ['../shared.py', '__pycache__/scoring.py', '../lib']
    (path / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    approve(path, _passing_report(), 'Jane', content_hashes(path), [])

    (tmp_path / 'shared.py').write_text('X = 2\n', encoding='utf-8')
    (path / '__pycache__' / 'scoring.py').write_text('Y = 2\n', encoding='utf-8')
    (tmp_path / 'lib' / 'pkg' / '__init__.py').write_text('Z = 2\n', encoding='utf-8')

    changed = 'changed: ../lib/pkg/__init__.py, ../shared.py, __pycache__/scoring.py'
    assert changed in approval_check(path).details
    assert approval_check(path).status == 'fail'  # an unreadable record never passes
