"""The gate of a build refuses what ``deepgym check`` refuses, before it runs anything."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.core import DeepGym
from deepgym.factory.build_ending import ending
from deepgym.factory.builder_gate import gate_build
from deepgym.factory.check import check_env
from deepgym.factory.scaffold import KINDS, scaffold
from deepgym.models import EnvMetadata
from deepgym.qa import QAReport
from deepgym.registry import _SESSION_SETTINGS
from tests.test_build_ending import _gated
from tests.test_qa_artifact_checks import _SOUND, _TOTALS, _ledger, _write
from tests.test_qa_mutants import needs_sandbox

_STATIC = ['files', 'metadata', 'verifier_source']


def _gate(gym: Path) -> QAReport:
    note = gym.parent.parent / 'SOURCE.md'
    note.write_text('A fix and its parent revision.')
    return gate_build(gym, 'local', note)


def _metadata(gym: Path, **changes: object) -> None:
    path = gym / 'metadata.json'
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))


@pytest.mark.parametrize(
    ('spoil', 'name', 'said'),
    [
        # A build in ten had one: nothing but `deepgym check` said so.
        (
            lambda gym: _metadata(gym, description='Labels.'),
            'metadata',
            'description: Extra inputs',
        ),
        (lambda gym: _metadata(gym, support_files=['lost.py']), 'files', 'lost.py'),
        (
            lambda gym: (gym / 'verifier.py').write_text('def verify(:'),
            'verifier_source',
            'invalid',
        ),
    ],
    ids=['unknown-key', 'missing-file', 'half-a-verifier'],
)
def test_what_check_refuses_ends_the_gate_before_anything_runs(
    spoil: Mock, name: str, said: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym = scaffold('cents', 'function', tmp_path / 'envs')
    spoil(gym)
    client = Mock()
    monkeypatch.setattr('deepgym.factory.builder_gate.qa_client', client)

    report = _gate(gym)

    client.assert_not_called()  # Nor does it need a sandbox that works.
    assert report.status == 'fail' and [check.name for check in report.checks] == _STATIC
    (refused,) = [check for check in report.checks if check.status == 'fail']
    assert refused.name == name and said in refused.details
    assert refused in check_env(gym, DeepGym(mode='local'))  # The same words.


def test_an_unknown_key_of_a_multi_turn_gym_is_all_that_is_wrong_with_it(tmp_path: Path) -> None:
    """Its type cannot be read then. A gym with an episode misses no reference solution."""
    gym = _ledger(tmp_path, _SOUND, _write(_TOTALS))
    _metadata(gym, description='Labels.')

    report = _gate(gym)

    assert [check.name for check in report.checks if check.status != 'pass'] == ['metadata']
    verdict, _ = ending(_gated('local', *report.checks)).splitlines()
    assert 'This does not hold: metadata.json has only keys that DeepGym knows' in verdict


@needs_sandbox
def test_a_failed_case_without_a_reason_fails_the_gate_as_it_fails_check(tmp_path: Path) -> None:
    gym = scaffold('cents', 'function', tmp_path / 'envs')
    with (gym / 'verifier.py').open('a') as verifier:
        verifier.write(
            '\n_grade = verify\ndef verify(solution_path, test_cases_path=None):\n'
            '    grade = _grade(solution_path, test_cases_path)\n'
            "    for case in grade['cases']:\n        case.update(actual_summary='', error=None)\n"
            '    return grade\n'
        )
    for checks in (_gate(gym).checks, check_env(gym, DeepGym(mode='local'))):
        (protocol,) = [check for check in checks if check.name == 'protocol']
        assert protocol.status == 'fail'
        assert protocol.details.startswith('failed cases without a reason: ')


@needs_sandbox
@pytest.mark.parametrize('kind', [kind for kind in KINDS if kind != 'multi-turn'])
def test_a_gym_that_passes_the_gate_holds_all_that_check_asks_for(
    kind: str, tmp_path: Path
) -> None:
    gym = scaffold('cents', kind, tmp_path / 'envs')
    report = _gate(gym)
    asked = {check.name for check in check_env(gym, DeepGym(mode='local'))} - {'approval'}
    assert asked <= {check.name for check in report.checks}


def test_check_knows_each_key_that_a_folder_can_set_for_its_sessions() -> None:
    assert set(_SESSION_SETTINGS) <= EnvMetadata.model_fields.keys()


@needs_sandbox
def test_a_multi_turn_gym_that_limits_its_actions_passes_check_and_the_gate(
    tmp_path: Path,
) -> None:
    gym = _ledger(tmp_path, _SOUND, _write(_TOTALS))
    assert 'allowed_actions' in json.loads((gym / 'metadata.json').read_text())
    checks = check_env(gym, DeepGym(mode='local'))
    assert {check.name: check.status for check in checks if check.status != 'pass'} == {
        'approval': 'skip'
    }
    report = _gate(gym)
    assert report.passed and 'protocol' in {check.name for check in report.checks}
