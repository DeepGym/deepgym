"""The verl tool's first call opens the sandbox, then acts in a shell and shows a desktop."""

import base64
import sys
import types

import pytest

from deepgym.models import MultiTurnEnvironment, Observation
from deepgym.session import LocalBackend, Session
from tests.test_integrations_verl_tool import ENV, _rollout, verl  # noqa: F401 - the stand-in verl
from tests.trace_samples import png

WRITE = {'action_type': 'bash', 'content': 'echo hello >> out.txt && echo wrote'}
DONE = {'action_type': 'done'}


class _Desktop(LocalBackend):
    """A local backend whose desktop always shows the same small PNG."""

    def start_desktop(self) -> None:
        """Pretend a desktop started."""

    def screenshot(self) -> str:
        """Return the sample PNG."""
        return base64.b64encode(png()).decode()


@pytest.fixture()
def desktop(
    verl: types.ModuleType,  # noqa: F811 - the fixture imported above
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Load a desktop env and run its sessions on the local desktop stand-in."""
    env = ENV.model_copy(
        update={'desktop': True, 'allowed_actions': frozenset({'bash', 'screenshot', 'done'})}
    )

    def start(self: object, env: MultiTurnEnvironment) -> tuple[Session, Observation]:
        session = Session(env, _Desktop())
        return session, session.start()

    monkeypatch.setattr(verl, 'load_environment', lambda name, variant=0: env)
    monkeypatch.setattr(verl.DeepGymSessionTool, '_start', start)
    for name in ('verl.utils', 'verl.utils.dataset'):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    vision = types.ModuleType('verl.utils.dataset.vision_utils')
    vision.process_image = lambda image: image
    monkeypatch.setitem(sys.modules, 'verl.utils.dataset.vision_utils', vision)
    # These tests check the text; the picture's decoding needs Pillow, which CI may lack.
    pil, image = types.ModuleType('PIL'), types.ModuleType('PIL.Image')
    image.open = lambda file: file
    pil.Image = image
    monkeypatch.setitem(sys.modules, 'PIL', pil)
    monkeypatch.setitem(sys.modules, 'PIL.Image', image)


@pytest.mark.parametrize('strict', [False, True])
def test_a_shell_first_call_applies_its_action(
    verl: types.ModuleType,  # noqa: F811 - the fixture imported above
    strict: bool,
) -> None:
    _, output, responses = _rollout(verl, [WRITE, DONE], end_on_invalid_action=strict)

    assert responses[0].strip() == 'wrote'
    assert output.reward_score == 1.0
    assert output.extra_fields['reward_extra_info']['invalid_actions'] == 0.0


def test_parallel_first_calls_all_apply(
    verl: types.ModuleType,  # noqa: F811 - the fixture imported above
) -> None:
    _, output, responses = _rollout(
        verl, [[WRITE, {'action_type': 'bash', 'content': 'echo second'}], DONE]
    )

    assert sorted(response.strip() for response in responses[:2]) == ['second', 'wrote']
    assert output.reward_score == 1.0


def test_setup_output_comes_before_the_first_actions_output(
    verl: types.ModuleType,  # noqa: F811 - the fixture imported above
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = ENV.model_copy(update={'setup_script': 'echo ready'})
    monkeypatch.setattr(verl, 'load_environment', lambda name, variant=0: env)

    _, output, responses = _rollout(verl, [WRITE, DONE])

    assert responses[0].split() == ['ready', 'wrote']
    assert output.reward_score == 1.0


@pytest.mark.parametrize('strict', [False, True])
@pytest.mark.usefixtures('desktop')
def test_a_desktop_first_call_shows_the_screen_without_acting(
    verl: types.ModuleType,  # noqa: F811 - the fixture imported above
    strict: bool,
) -> None:
    _, output, responses = _rollout(verl, [WRITE, DONE], end_on_invalid_action=strict)

    assert responses[0] == verl._STARTED_NOTE
    assert output.reward_score == 0.0
    assert output.extra_fields['reward_extra_info']['invalid_actions'] == 0.0


@pytest.mark.usefixtures('desktop')
def test_a_desktop_episode_that_starts_with_a_screenshot_then_acts(
    verl: types.ModuleType,  # noqa: F811 - the fixture imported above
) -> None:
    _, output, responses = _rollout(verl, [{'action_type': 'screenshot'}, WRITE, DONE])

    assert responses[:2] == [None, 'wrote\n']
    assert output.reward_score == 1.0
