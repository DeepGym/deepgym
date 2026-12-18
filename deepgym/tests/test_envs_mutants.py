"""Every shipped single-turn environment fails the mutants of its own reference: the check
`deepgym qa ENV --mutants` adds passes, with equivalent mutants marked beside the verifier.

Too slow for every run (about 10 CPU minutes, mostly mutants that loop until the run's
timeout), so it runs when asked: DEEPGYM_ENV_MUTANTS=1 pytest tests/test_envs_mutants.py -n 2
"""

import os

import pytest

from deepgym.core import DeepGym
from deepgym.qa.gate import reference_mutation_check
from deepgym.registry import load_environment_dir
from tests.conftest import ENVS_DIR

pytestmark = pytest.mark.skipif(
    os.environ.get('DEEPGYM_ENV_MUTANTS') != '1', reason='runs with DEEPGYM_ENV_MUTANTS=1'
)

# A Python reference: the kind a local run mutates. Not here: the patch references of
# oss_python_fixes (their mutants need a docker, modal or e2b judge) and jq_repair's jq.
# cli_task and api_request are left out too: on macOS their confined runs cannot judge
# the reference (cli_task's verifier starts processes, api_request's gets PermissionError).
_UNJUDGED = {'cli_task', 'tool_use/api_request'}
_REFERENCES = [
    path.parent.relative_to(ENVS_DIR).as_posix() for path in ENVS_DIR.rglob('reference_solution.py')
]
_ENVS = sorted(
    name for name in _REFERENCES if not name.startswith('multi_turn/') and name not in _UNJUDGED
)


@pytest.mark.parametrize('env_name', _ENVS)
def test_builtin_env_fails_its_own_mutants(env_name: str, local_dg: DeepGym) -> None:
    check = reference_mutation_check(load_environment_dir(ENVS_DIR / env_name), local_dg)

    assert check.passed, f'{env_name}: {check.details}'
