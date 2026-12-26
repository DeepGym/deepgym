"""Every shipped single-turn environment fails the mutants of its own reference: the check
`deepgym qa ENV --mutants` adds passes, with equivalent mutants marked beside the verifier.

Eight environments are slow. The mutants of four loop and wait out the run's 30 s timeout,
about 8 CPU minutes in all. Four bug-fix tasks run about 190 mutants, each on up to 990 cases.
They run when asked:
DEEPGYM_ENV_MUTANTS=1 pytest tests/test_envs_mutants.py -n 2
"""

import os

import pytest

from deepgym.core import DeepGym
from deepgym.qa.gate import reference_mutation_check
from deepgym.registry import load_environment_dir
from tests.conftest import ENVS_DIR
from tests.test_qa_mutants import needs_sandbox

# Every built-in single-turn environment with a Python reference, a patch included: the kind a
# local run mutates. Not here: jq_repair's jq. cli_task and api_request are left out too: on
# macOS their confined runs cannot judge the reference (cli_task's verifier starts
# processes, api_request's gets PermissionError).
_ENVS = [
    'anagram_check',
    'binary_search',
    'climbing_stairs',
    'coin_change',
    'cyber/cve_2021_44228_log_triage',
    'cyber/web_path_traversal_toy',
    'file_organizer',
    'fizzbuzz',
    'group_anagrams',
    'house_robber',
    'level_order_traversal',
    'longest_common_subsequence',
    'longest_consecutive',
    'matrix_spiral',
    'max_subarray',
    'merge_intervals',
    'oss_python_fixes/distinct_permutations',
    'oss_python_fixes/empty_range',
    'oss_python_fixes/inexact_range',
    'oss_python_fixes/range_equality',
    'oss_python_fixes/split_after',
    'oss_python_fixes/zip_broadcast',
    'palindrome_check',
    'python_sorting',
    'remove_duplicates',
    'reverse_string',
    'roman_to_integer',
    'rotate_array',
    'string_manipulation',
    'tool_use/data_pipeline',
    'top_k_frequent',
    'two_sum',
    'valid_parentheses',
]
_UNJUDGED = {'cli_task', 'tool_use/api_request'}
_SLOW = {
    'binary_search',
    'level_order_traversal',
    'longest_consecutive',
    'oss_python_fixes/distinct_permutations',
    'oss_python_fixes/inexact_range',
    'oss_python_fixes/range_equality',
    'oss_python_fixes/zip_broadcast',
    'python_sorting',
}
_RUN_SLOW = os.environ.get('DEEPGYM_ENV_MUTANTS') == '1'


def test_the_list_holds_every_env_a_local_run_mutates() -> None:
    references = {
        path.parent.relative_to(ENVS_DIR).as_posix()
        for path in ENVS_DIR.rglob('reference_solution.*')
        if path.suffix in ('.py', '.diff')
    }
    single_turn = {name for name in references if not name.startswith('multi_turn/')}

    assert sorted(single_turn - _UNJUDGED) == _ENVS


@needs_sandbox
@pytest.mark.parametrize(
    'env_name',
    [
        pytest.param(
            name,
            marks=pytest.mark.skipif(
                name in _SLOW and not _RUN_SLOW, reason='slow: runs with DEEPGYM_ENV_MUTANTS=1'
            ),
        )
        for name in _ENVS
    ],
)
def test_builtin_env_fails_its_own_mutants(env_name: str, local_dg: DeepGym) -> None:
    check = reference_mutation_check(load_environment_dir(ENVS_DIR / env_name), local_dg)

    assert check.passed, f'{env_name}: {check.details}'
    assert 'stale' not in check.details
