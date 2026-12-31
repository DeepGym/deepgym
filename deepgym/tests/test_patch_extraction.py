"""How a patch is picked out of what a model wrote, which happens on the host."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym import DeepGym, Environment, SWEBenchProEnvironment
from deepgym.benchmark_envs import PatchVerifier, RepoPatchEnvironment
from deepgym.cybergym_artifacts import CyberGymPatchEnvironment, extract_patch
from deepgym.integrations.verl import extract_code
from tests.test_patch_tampering import _CALC, _FIX, _diff, _env

_DIFF = 'diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-1\n+2\n'
_WRONG = _DIFF.replace('+2', '+3')
_RENAME = 'diff --git a/x b/y\nsimilarity index 100%\nrename from x\nrename to y\n'
_LOG = (
    '=== RUN   TestX\n--- FAIL: TestX (0.00s)\n    x_test.go:9:\n        \tDiff:\n'
    '        \t--- Expected\n        \t+++ Actual\n        \t@@ -1 +1 @@\nFAIL\n'
)
_BOTH = pytest.mark.parametrize(
    'extract', [PatchVerifier.extract_patch, extract_patch], ids=['a repository', 'CyberGym']
)
_BLANK = pytest.mark.parametrize('blank', [' \n', '\n'], ids=['with a space', 'empty'])
_CALLS_IT = 'import deepgym_solution\nreturn float(deepgym_solution.apply_patch("", {}) == {})\n'
_IN_TRAINING = pytest.mark.parametrize(
    'env',
    [
        Environment(task='Fix it.', verifier_code=_CALLS_IT),
        SWEBenchProEnvironment(),
        RepoPatchEnvironment(task='Fix it.', repo_dir='/w', test_command='pytest'),
        CyberGymPatchEnvironment(),
    ],
    ids=['apply_patch', 'SWE-bench Pro', 'a repository', 'CyberGym'],
)
_BARE = pytest.mark.parametrize(
    'bare', ['So:\n\n{}\nThen:\n', '~~~diff\n{}~~~\n', '```diff title="x"\n{}```\n']
)


@_BOTH
@pytest.mark.parametrize('blank', ['\n', '\f\n', '\u2003\n'], ids=['lines', 'form feeds', 'odd'])
def test_a_long_answer_is_read_in_no_time(extract: Callable[[str], str], blank: str) -> None:
    """Nothing else is graded meanwhile, and nobody's clock runs."""
    started = time.perf_counter()
    extract('```diff' + blank * 40_000)
    assert time.perf_counter() - started < 1


@_BOTH
@pytest.mark.parametrize('rest', ['\n', '  \n', '\r\n', '\n\n \n'])
@pytest.mark.parametrize('fence', ['```diff', '```PATCH', '```'])
def test_a_fenced_diff_is_found(extract: Callable[[str], str], fence: str, rest: str) -> None:
    assert extract(f'Here you go:\n{fence}{rest}{_DIFF}```\nDone.') == _DIFF


def test_a_first_line_that_is_indented_begins_a_diff_too() -> None:
    diff = _DIFF.partition('\n')[2]
    assert PatchVerifier.extract_patch(f'```\n1 failed\n```\n\n```diff\n  {diff}```\n') == diff


@_BOTH
@pytest.mark.parametrize('end', ['\n', '\r\n'])
def test_the_log_of_a_test_is_no_diff(extract: Callable[[str], str], end: str) -> None:
    """Go prints three dashes in front of each test, and testify a diff that is indented."""
    diff, log = _DIFF.replace('\n', end), _LOG.replace('\n', end)
    assert extract(f'It fails:\n\n```\n{log}```\n\n```diff\n{diff}```\n') == diff


@_BOTH
@pytest.mark.parametrize('diff', [_DIFF, _RENAME])
def test_the_first_diff_counts(extract: Callable[[str], str], diff: str) -> None:
    reply = f'```\n{_LOG}```\n\n```diff\n{diff}```\n\nOr:\n\n```diff\n{_WRONG}```\n'
    assert extract(reply) == diff


@_IN_TRAINING
@pytest.mark.parametrize('diff', [_DIFF, _RENAME])
@pytest.mark.parametrize('behind', ['```bash\npytest\n```', '```\n1 passed\n```\nOK.', _LOG])
def test_in_training_the_last_diff_counts(env: Environment, diff: str, behind: str) -> None:
    """What stands behind it can be a command, or what a test prints."""
    behind = f'```\n{_LOG}```' if behind == _LOG else behind
    reply = f'```diff\n{diff}```\n\nNow run it:\n\n{behind}\n'
    assert extract_code(reply, env) == diff
    assert extract_code(f'```diff\n{_WRONG}```\n\nBetter:\n\n{reply}', env) == diff


@_IN_TRAINING
def test_a_block_counts_before_a_diff_in_the_text(env: Environment) -> None:
    reply = f'So far it is:\n\n{_WRONG}\nBetter:\n\n```diff\n{_DIFF}```\n\n```\n1 passed\n```\n'
    assert extract_code(reply, env) == _DIFF
    assert PatchVerifier.extract_patch(reply) == extract_patch(reply) == _DIFF


@_IN_TRAINING
@_BARE
def test_in_training_the_whole_answer_counts_if_no_block_holds_a_diff(
    env: Environment, bare: str
) -> None:
    reply = f'{bare.format(_DIFF)}\n```bash\npytest\n```\nOK.'
    assert extract_code(reply, env) == reply


def test_only_a_task_that_takes_a_patch_looks_for_one() -> None:
    """What defines a name that the verifier calls comes first, then a diff, then the last block."""
    code = 'def f(x):\n    return x\n'
    calls = 'from deepgym_solution import load_solution\nsol = load_solution(solution_path)\n'
    either = f'{calls}if sol.f(1) == sol.g(1):\n    return 1.0\n{_CALLS_IT}'
    reply = f'```python\n{code}```\n\n```diff\n{_DIFF}```\n\n```json\n{{}}\n```\n'

    def taken(verifier: str) -> str:
        return extract_code(reply, Environment(task='t', verifier_code=verifier))

    assert taken(either) == code
    assert taken(_CALLS_IT) == _DIFF
    assert taken('# Not with apply_patch().\nreturn 1.0') == '{}\n'


@_BOTH
@_BLANK
@pytest.mark.parametrize(
    ('form', 'behind'), [('{}', ''), ('```diff\n{}```', ''), ('Fix:\n```\n{}\n\n```\n', '\n\n')]
)
def test_blank_lines_at_the_end_of_a_diff_stay(
    extract: Callable[[str], str], blank: str, form: str, behind: str
) -> None:
    diff = _DIFF + blank * 2

    assert extract(form.format(diff)) == diff + behind


@_BLANK
def test_a_right_fix_that_ends_in_blank_lines_scores_in_full(
    tmp_path: Path, sandbox_dg: DeepGym, blank: str
) -> None:
    """They are lines of its last hunk here, which git refuses without them. Git writes them with a
    space, which a model may leave out."""
    env = _env(tmp_path, {'calc.py': f'{_CALC}\n\n'})
    fix = _diff(Path(env.repo_dir), {'calc.py': f'{_FIX["calc.py"]}\n\n'})
    assert fix.endswith('b\n \n \n')
    answer = fix.removesuffix(' \n' * 2) + blank * 2

    result = sandbox_dg.run(env, f'```diff\n{answer}\n```')

    assert (result.score, result.error_type) == (1.0, None)


@pytest.mark.parametrize('read', [lambda reply, env: reply, extract_code], ids=['dg.run', 'verl'])
@pytest.mark.parametrize(('change', 'score'), [('a + b', 1.0), ('a * b', 0.0)])
def test_a_fix_in_four_backticks_can_end_in_a_line_with_three(
    tmp_path: Path,
    sandbox_dg: DeepGym,
    read: Callable[[str, Environment], str],
    change: str,
    score: float,
) -> None:
    usage = 'Use it:\n\n```python\nadd(1, {})\n```\n'
    env = _env(tmp_path, {'usage.md': usage.format(1)})
    fix = _diff(Path(env.repo_dir), {**_FIX, 'usage.md': usage.format(2)})
    assert fix.endswith('\n ```\n')
    reply = f'````diff\n{fix.replace("a + b", change)}````\n'

    assert sandbox_dg.run(env, read(reply, env)).score == score


@pytest.mark.parametrize(
    ('reply', 'score'),
    [
        ('So:\n\n{fix}\nThen:\n\n```bash\npytest\n```\n', 1.0),
        ('~~~diff\n{fix}\n~~~\n', 1.0),
        ('```diff title="x"\n{fix}\n```\n', 1.0),
        ('So:\n\n{fix}', 1.0),
        ('So:\n\n{wrong}\n\nBetter:\n\n{fix}\n', 0.0),
    ],
)
def test_a_right_fix_in_the_text_scores_in_full_if_it_is_the_only_one(
    tmp_path: Path, sandbox_dg: DeepGym, reply: str, score: float
) -> None:
    env = _env(tmp_path)
    fix = _diff(Path(env.repo_dir), _FIX).removesuffix('\n')
    wrong = fix.replace('a + b', 'a * b')
    assert wrong != fix

    assert sandbox_dg.run(env, reply.format(fix=fix, wrong=wrong)).score == score
