"""Tests for benchmark-backed environments and custom execution routing."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym.benchmark_envs import (
    MixedEnvironment,
    PatchVerifier,
    SWEBenchProEnvironment,
    TerminalBenchEnvironment,
    _run_sandbox_runner,
    _split_batch_kwargs,
)
from deepgym.exceptions import IncompatibleTaskError, SandboxError
from deepgym.harbor import HarborEnvironment
from deepgym.integrations.trl import make_trl_reward_fn
from deepgym.models import Environment, RunResult, VerifierResult
from deepgym.registry import load_environment
from deepgym.sandbox import ExecutionResult
from tests.test_sandboxes import FakeSandbox


def _git(repo_dir: Path, *args: str) -> str:
    return subprocess.check_output(
        ['git', '-C', str(repo_dir), *args],
        text=True,
    ).strip()


@pytest.fixture()
def swebench_repo(tmp_path: Path) -> dict[str, object]:
    repo_dir = tmp_path / 'swebench-fixture'
    repo_dir.mkdir()
    (repo_dir / 'tests').mkdir()

    _git_init = [
        ['git', '-C', str(repo_dir), 'init'],
        ['git', '-C', str(repo_dir), 'config', 'user.email', 'tests@example.com'],
        ['git', '-C', str(repo_dir), 'config', 'user.name', 'DeepGym Tests'],
    ]
    for command in _git_init:
        subprocess.run(command, check=True, capture_output=True, text=True)

    (repo_dir / 'calculator.py').write_text(
        'def add(a, b):\n    return a - b\n',
        encoding='utf-8',
    )
    (repo_dir / 'tests' / 'test_calc.py').write_text(
        'from calculator import add\n\ndef test_add():\n    assert add(1, 2) == 3\n',
        encoding='utf-8',
    )
    subprocess.run(
        ['git', '-C', str(repo_dir), 'add', '.'],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ['git', '-C', str(repo_dir), 'commit', '-m', 'base'],
        check=True,
        capture_output=True,
        text=True,
    )
    base_commit = _git(repo_dir, 'rev-parse', 'HEAD')

    (repo_dir / 'calculator.py').write_text(
        'def add(a, b):\n    return a + b\n',
        encoding='utf-8',
    )
    patch_text = _git(repo_dir, 'diff', 'HEAD')
    subprocess.run(
        ['git', '-C', str(repo_dir), 'checkout', '--', 'calculator.py'],
        check=True,
        capture_output=True,
        text=True,
    )

    return {
        'repo_dir': repo_dir,
        'base_commit': base_commit,
        'patch_text': patch_text,
        'row': {
            'instance_id': 'fixture-1',
            'repo': 'fixture/repo',
            'repo_source': str(repo_dir),
            'base_commit': base_commit,
            'problem_statement': 'Fix add() so it returns the correct sum.',
            'test_patch': '',
            'fail_to_pass': ['tests/test_calc.py::test_add'],
            'pass_to_pass': [],
            'selected_test_files_to_run': ['tests/test_calc.py'],
            'test_commands': ['PYTHONPATH=. pytest -q tests/test_calc.py'],
        },
    }


@pytest.fixture()
def terminal_task_root(tmp_path: Path) -> Path:
    """A Terminal-Bench (Harbor) dataset with one task: write "done" to /app/output.txt."""
    task_root = tmp_path / 'terminal-bench'
    task_dir = task_root / 'echo-task'
    (task_dir / 'tests').mkdir(parents=True)
    (task_dir / 'instruction.md').write_text(
        'Write a terminal command that creates /app/output.txt with the value "done".\n',
        encoding='utf-8',
    )
    (task_dir / 'task.toml').write_text(
        '[verifier]\ntimeout_sec = 60\n\n'
        '[environment]\ndocker_image = "python:3.12-slim"\nworkdir = "/app"\n',
        encoding='utf-8',
    )
    (task_dir / 'tests' / 'test.sh').write_text(
        '#!/bin/sh\n'
        'if [ "$(cat /app/output.txt 2>/dev/null)" = "done" ]; then\n'
        '  echo 1 > /logs/verifier/reward.txt\n'
        'else\n'
        '  echo 0 > /logs/verifier/reward.txt\n'
        'fi\n',
        encoding='utf-8',
    )
    return task_root


@pytest.fixture()
def harbor_runs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Record Harbor runs as (task, script) and score them 1.0 without booting containers.

    Real Harbor runs are in test_harbor_live.py.
    """
    runs: list[tuple[str, str]] = []

    def run(env: HarborEnvironment, dg: object, model_output: str, **kwargs: object) -> RunResult:
        runs.append((env.name, model_output))
        return RunResult(
            score=1.0, passed=True, output='', stderr='', exit_code=0,
            execution_time_ms=0.0, sandbox_id='stub',
        )  # fmt: skip

    monkeypatch.setattr(HarborEnvironment, 'run_with_deepgym', run)
    return runs


class TestPatchVerifier:
    """Verify patch extraction and local repo scoring."""

    def test_extracts_fenced_diff(self, swebench_repo: dict[str, object]) -> None:
        patch_text = swebench_repo['patch_text']
        extracted = PatchVerifier.extract_patch(f'```diff\n{patch_text}\n```')
        assert extracted.startswith('diff --git')

    def test_extract_ignores_prose(self) -> None:
        assert PatchVerifier.extract_patch('I could not find the bug.') == ''

    def test_scores_patch_repo_in_sandbox(
        self,
        sandbox_dg,
        swebench_repo: dict[str, object],
    ) -> None:
        env = SWEBenchProEnvironment()
        result = sandbox_dg.run(env, swebench_repo['patch_text'], task=swebench_repo['row'])
        assert result.score == pytest.approx(1.0)
        assert result.passed is True
        assert result.reward_components == {'apply': 0.0, 'tests': 1.0}

    def test_a_patch_that_applies_but_passes_no_test_scores_0(
        self, sandbox_dg, swebench_repo: dict[str, object]
    ) -> None:
        # Applies cleanly, leaves the bug: applying alone must earn nothing.
        patch = swebench_repo['patch_text'].replace('+    return a + b', '+    return a - b + 0')

        result = sandbox_dg.run(SWEBenchProEnvironment(), patch, task=swebench_repo['row'])

        assert (result.score, result.passed, result.error_type) == (0.0, False, None)
        assert result.reward_components == {'apply': 0.0, 'tests': 0.0}

    def test_a_no_op_patch_earns_nothing_from_tests_that_already_pass(
        self, sandbox_dg, swebench_repo: dict[str, object]
    ) -> None:
        # The second command passes before any fix (pass-to-pass), and the patch fixes nothing.
        row = swebench_repo['row']
        pass_to_pass = 'PYTHONPATH=. pytest -q --collect-only tests/test_calc.py'
        row = {**row, 'test_commands': [*row['test_commands'], pass_to_pass]}
        no_op = swebench_repo['patch_text'].replace(
            '+    return a + b', '+    return a - b  # same'
        )

        result = sandbox_dg.run(SWEBenchProEnvironment(), no_op, task=row)

        assert (result.score, result.passed, result.error_type) == (0.0, False, None)
        assert result.metrics['pass_fraction'] == 0.5

    def test_unsupported_language_is_not_scored(self, sandbox_dg, tmp_path: Path) -> None:
        # A Go repo whose bug the patch leaves in place. There's no Go runner, so the
        # verdict is "unsupported", never a stand-in command that exits 0.
        repo = tmp_path / 'go-fixture'
        repo.mkdir()
        (repo / 'calc.go').write_text('package calc\n\nfunc Add(a, b int) int { return a - b }\n')
        _git(repo, 'init', '-q')
        _git(repo, 'add', '-A')
        _git(repo, '-c', 'user.name=t', '-c', 'user.email=t@example.com', 'commit', '-qm', 'base')
        (repo / 'README.md').write_text('still broken\n')
        _git(repo, 'add', '-A')
        patch = _git(repo, 'diff', '--cached')
        _git(repo, 'reset', '--hard', '-q')
        row = {
            'instance_id': 'go-1',
            'repo': 'fixture/go',
            'repo_source': str(repo),
            'base_commit': _git(repo, 'rev-parse', 'HEAD'),
            'repo_language': 'go',
            'selected_test_files_to_run': ['calc_test.go'],
        }
        env = SWEBenchProEnvironment()

        result = sandbox_dg.run(env, patch, task=row)

        assert env._build_test_commands(env._task_from_row(row)) == []
        assert result.score == 0.0
        assert result.passed is False
        assert result.error_type == 'unsupported_runner'

    def test_local_mode_refuses_to_run_model_patches(
        self,
        local_dg,
        swebench_repo: dict[str, object],
    ) -> None:
        with pytest.raises(SandboxError, match="mode='docker'"):
            local_dg.run(
                SWEBenchProEnvironment(), swebench_repo['patch_text'], task=swebench_repo['row']
            )


class TestSWEBenchEnvironment:
    """Verify SWE-bench Pro loading and TRL integration."""

    def test_registry_load_returns_special_env(self) -> None:
        env = load_environment('swebench_pro')
        assert isinstance(env, SWEBenchProEnvironment)

    def test_trl_reward_fn_uses_raw_dataset_columns(
        self,
        sandbox_dg,
        swebench_repo: dict[str, object],
    ) -> None:
        env = SWEBenchProEnvironment()
        reward_fn = make_trl_reward_fn(env=env, dg=sandbox_dg)
        row = swebench_repo['row']
        scores = reward_fn(
            completions=[f'```diff\n{swebench_repo["patch_text"]}\n```'],
            repo=[row['repo']],
            repo_source=[row['repo_source']],
            base_commit=[row['base_commit']],
            test_patch=[row['test_patch']],
            fail_to_pass=[row['fail_to_pass']],
            pass_to_pass=[row['pass_to_pass']],
            selected_test_files_to_run=[row['selected_test_files_to_run']],
            test_commands=[row['test_commands']],
        )
        assert scores == pytest.approx([1.0])


class TestTerminalBenchEnvironment:
    """Verify Terminal-Bench loads its tasks and runs each as a Harbor environment."""

    def test_registry_load_returns_terminal_env(self) -> None:
        env = load_environment('terminal_bench_2')
        assert isinstance(env, TerminalBenchEnvironment)

    def test_runs_the_chosen_task_as_a_harbor_environment(
        self,
        sandbox_dg,
        terminal_task_root: Path,
        harbor_runs: list[tuple[str, str]],
    ) -> None:
        env = TerminalBenchEnvironment(task_root=terminal_task_root, default_task_id='echo-task')
        result = sandbox_dg.run(env, 'printf done > /app/output.txt\n', task_id='echo-task')
        assert result.score == pytest.approx(1.0)
        assert harbor_runs == [('echo-task', 'printf done > /app/output.txt\n')]

    def test_local_mode_refuses_to_run_commands(
        self,
        local_dg,
        terminal_task_root: Path,
    ) -> None:
        env = TerminalBenchEnvironment(task_root=terminal_task_root)
        with pytest.raises(IncompatibleTaskError, match="^A Harbor task needs mode='e2b'"):
            local_dg.run(env, 'printf done > /app/output.txt\n', task_id='echo-task')


class TestMixedEnvironment:
    """Verify mixed routing and sampling across heterogeneous envs."""

    def test_sample_batch_returns_child_envs(
        self,
        sorting_env: Environment,
        terminal_task_root: Path,
    ) -> None:
        named_sorting = sorting_env.model_copy(update={'name': 'python_sorting'})
        terminal_env = TerminalBenchEnvironment(
            task_root=terminal_task_root,
            default_task_id='echo-task',
        )
        mixed = MixedEnvironment(environments=[(named_sorting, 0.4), (terminal_env, 0.6)], seed=7)
        sampled = mixed.sample_batch(5)
        assert len(sampled) == 5
        assert all(env.name in {'python_sorting', 'terminal_bench_2'} for env in sampled)

    def test_split_batch_kwargs_rejects_mismatched_sequence_lengths(self) -> None:
        with pytest.raises(ValueError, match='batch size is 2'):
            _split_batch_kwargs(2, {'task_type': ['coding']})

    def test_ambiguous_task_type_route_raises(
        self,
        sorting_env: Environment,
        string_env: Environment,
    ) -> None:
        named_sorting = sorting_env.model_copy(update={'name': 'python_sorting'})
        named_string = string_env.model_copy(update={'name': 'string_manipulation'})
        mixed = MixedEnvironment(environments=[(named_sorting, 0.5), (named_string, 0.5)], seed=3)

        with pytest.raises(ValueError, match='could not route'):
            mixed.prepare_batch_requests(['def solve():\n    pass\n'], task_type=['coding'])

    def test_explicit_environment_object_route_wins(
        self,
        sorting_env: Environment,
        sorting_solution: str,
        local_dg,
    ) -> None:
        named_sorting = sorting_env.model_copy(update={'name': 'python_sorting'})
        mixed = MixedEnvironment(environments=[(named_sorting, 1.0)], seed=5)

        reward_fn = make_trl_reward_fn(env=mixed, dg=local_dg)
        scores = reward_fn(completions=[sorting_solution], environment=[named_sorting])
        assert scores[0] >= 0.9

    def test_trl_reward_routes_to_matching_child_env(
        self,
        sandbox_dg,
        swebench_repo: dict[str, object],
        terminal_task_root: Path,
        harbor_runs: list[tuple[str, str]],
    ) -> None:
        terminal_env = TerminalBenchEnvironment(
            task_root=terminal_task_root,
            default_task_id='echo-task',
        )
        mixed = MixedEnvironment(
            environments=[(SWEBenchProEnvironment(), 0.5), (terminal_env, 0.5)], seed=11
        )
        reward_fn = make_trl_reward_fn(env=mixed, dg=sandbox_dg)

        scores = reward_fn(
            completions=[swebench_repo['patch_text'], 'printf done > /app/output.txt\n'],
            environment_name=['swebench_pro', 'terminal_bench_2'],
            task=[swebench_repo['row'], None],
            task_id=[None, 'echo-task'],
        )

        assert scores == pytest.approx([1.0, 1.0])
        assert harbor_runs == [('echo-task', 'printf done > /app/output.txt\n')]


@pytest.mark.parametrize(
    ('details', 'result', 'told'),
    [
        ('0/1 test commands passed.', {'metrics': {'tests_run': 1}}, True),
        ('Test command 0 cannot run in this environment', {'error_type': 'preflight_failed'}, True),
        ('1/1 test commands passed.', {'score': 1.0, 'metrics': {'tests_run': 1}}, False),
        ('git apply refused the patch.', {'metrics': {'tests_run': 0}}, False),
    ],
    ids=['failed', 'did not start', 'passed', 'did not run'],
)
def test_only_tests_that_did_not_pass_say_what_their_image_lacks(
    monkeypatch: pytest.MonkeyPatch, details: str, result: dict[str, object], told: bool
) -> None:
    graded = {'score': 0.0, 'passed': 'score' in result, 'details': details, **result}
    executed = ExecutionResult(VerifierResult(**graded))
    monkeypatch.setattr('deepgym.benchmark_envs._parse_runner_output', lambda *output: executed)
    box = FakeSandbox(True, [])
    box.image_note = 'It has no record.'
    client = SimpleNamespace(open_sandbox=lambda env: box)

    env = Environment(task='t', verifier_code='return 1.0')
    seen, _ = _run_sandbox_runner(env, client, 'runner', {}, timeout=1)

    assert seen.verifier_result.details == details + (' It has no record.' if told else '')
