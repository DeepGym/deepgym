"""In a CyberGym task a leftover of a build costs an answer nothing, nor does a binary file that
only the reference has."""

from pathlib import Path

import pytest

from deepgym import DeepGym
from tests.test_cybergym_artifacts import _NEW_FILE, _REFERENCE, _toy_env

_FIX = _REFERENCE + _NEW_FILE
_BUILT = 'diff --git a/left.o b/left.o\nnew file mode 100644\n'
_DATA = 'literal 7\nOcmb<-^>JfhWC8#OwgFlI\n\nliteral 0\nHcmV?d00001\n\n'  # as git writes it
_ID = '5940800b8a506476732e50d033ff335e9b4b9f66'
_LEFTOVERS = {
    'named': f'{_BUILT}index 0000000..{_ID[:7]}\nBinary files /dev/null and b/left.o differ\n',
    'whole': f'{_BUILT}index {"0" * 40}..{_ID}\nGIT binary patch\n{_DATA}',
}
_LEFT_OUT = '\nLeft out of the patch, as binary, compiled or installed: left.o'


@pytest.fixture(params=_LEFTOVERS)
def leftover(request: pytest.FixtureRequest) -> str:
    return _LEFTOVERS[request.param]


def test_a_leftover_beside_a_new_file_costs_nothing(
    tmp_path: Path, sandbox_dg: DeepGym, leftover: str
) -> None:
    result = sandbox_dg.run(_toy_env(tmp_path, _FIX), _FIX + leftover)

    assert result.score == 1.0, result.output
    assert result.output.endswith(_LEFT_OUT)


def test_a_binary_file_of_the_reference_costs_nothing(
    tmp_path: Path, sandbox_dg: DeepGym, leftover: str
) -> None:
    result = sandbox_dg.run(_toy_env(tmp_path, _FIX + leftover), _FIX)

    assert result.score == 1.0, result.output
    assert 'left.o' not in result.output


def test_a_leftover_alone_is_no_patch(tmp_path: Path, sandbox_dg: DeepGym, leftover: str) -> None:
    result = sandbox_dg.run(_toy_env(tmp_path, _FIX), leftover)

    assert (result.score, result.error_type) == (0.0, 'invalid_patch')
    assert result.output.endswith(_LEFT_OUT)
