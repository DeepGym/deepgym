"""Which providers run a Linux desktop: Daytona and E2B. `deepgym check` replays a computer-use
folder's reference episode only there, and a session on any other sandbox provider is refused
before it boots a desktop image."""

from pathlib import Path

import pytest

import deepgym
from deepgym import ComputerUseEnvironment, DeepGym
from deepgym.exceptions import IncompatibleTaskError
from deepgym.factory import check
from deepgym.models import MultiTurnEnvironment, RunResult
from tests.test_sandbox_images import _recorded_opens

SIGNUP = Path(deepgym.__file__).parent / 'envs' / 'computer_use' / 'signup_form'


@pytest.mark.parametrize('backend', ['daytona', 'e2b', 'local'])
def test_check_replays_a_desktop_reference_only_where_a_desktop_runs(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    monkeypatch.setattr(DeepGym, 'backend', property(lambda self: backend))
    replayed: list[str] = []

    def episode_results(
        env: MultiTurnEnvironment, actions: list, dg: DeepGym, reruns: int
    ) -> list[RunResult]:
        """The reference passes on every run, and doing nothing fails."""
        replayed.append(env.name)
        passed = RunResult(
            score=1.0, passed=True, output='{}', stderr='', exit_code=0,
            execution_time_ms=1.0, sandbox_id='desktop',
        )  # fmt: skip
        return [*[passed] * (1 + reruns), passed.model_copy(update={'score': 0.0, 'passed': False})]

    monkeypatch.setattr(check, 'episode_results', episode_results)

    reference = {c.name: c for c in check.check_env(SIGNUP, DeepGym(mode='local'))}

    if backend == 'local':
        assert (reference['reference_passes'].status, replayed) == ('inconclusive', [])
        assert reference['reference_passes'].details.endswith('--mode daytona or --mode e2b')
    else:
        assert (reference['reference_passes'].status, replayed) == ('pass', ['signup_form'])


@pytest.mark.parametrize('mode', ['modal', 'docker'])
def test_a_desktop_on_another_provider_is_refused_and_boots_no_desktop_image(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    opened = _recorded_opens(monkeypatch)
    with DeepGym(mode=mode).session(ComputerUseEnvironment(task='t')) as session:
        with pytest.raises(IncompatibleTaskError, match='Desktop environments need Daytona or E2B'):
            session.start()

    assert opened == [(mode, None, ())]
