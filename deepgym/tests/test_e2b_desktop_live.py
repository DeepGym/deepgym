"""A live computer-use episode on an E2B desktop: doing nothing scores 0, the reference 1.

Opt in with DEEPGYM_LIVE_PROVIDERS=e2b; E2B sandboxes cost money.
"""

from deepgym import DeepGym, load_environment
from tests.live_providers import needs_live

pytestmark = needs_live('e2b')


def test_the_reference_passes_where_doing_nothing_scored_0() -> None:
    env = load_environment('settings_tabs', variant=0)
    assert env.reference_actions
    with DeepGym(mode='e2b').session(env) as session:
        assert session.start().screenshot
        untouched = session.score()
        assert untouched.has_verdict and untouched.score == 0.0
        for action in env.reference_actions:
            assert session.step(action).observation.screenshot
        result = session.score()
        assert result.passed and result.score == 1.0, result.output
