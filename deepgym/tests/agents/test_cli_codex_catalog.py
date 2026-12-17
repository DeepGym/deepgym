"""What the supervisor asks Codex for, read from the pinned release's bundled catalog.

``codex/<release>/catalog.json`` is the ``gpt-6.3-astra`` entry that the pinned release's
``codex debug models --bundled`` printed, as the ``PROVENANCE.md`` beside it says.
"""

from __future__ import annotations

import json
from unittest.mock import Mock

import pytest

from deepgym import _cli_worker
from deepgym.agents.versions import SUPPORTED_CLIS
from tests.agents.test_cli import FIXTURES

RELEASE = f'codex/{SUPPORTED_CLIS["openai"].version}'
CATALOG = json.loads((FIXTURES / RELEASE / 'catalog.json').read_text())


def maximum(monkeypatch: pytest.MonkeyPatch, catalog: dict, model: str) -> tuple[str, list]:
    """Return the level the supervisor picks for *model* and the settings it adds."""
    read = Mock(return_value=json.dumps(catalog).encode())
    monkeypatch.setattr(_cli_worker.subprocess, 'check_output', read)
    argv = ['codex', 'exec', '--model', model, '--', 'task']
    config = {'argv': argv, 'prefix': [], 'cwd': '/work', 'version_env': {}}
    level = _cli_worker._codex_maximum(config)
    assert argv[:4] == ['codex', 'exec', '--model', model] and argv[-2:] == ['--', 'task']
    return level, argv[4:-2]


def test_gpt_6_3_astra_starts_at_max_with_the_largest_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Its levels end with `persistent`; it uses 272,000 tokens unless told, of 872,000.
    level, settings = maximum(monkeypatch, CATALOG, 'gpt-6.3-astra')
    assert level == 'max'
    assert settings == [
        '--config',
        'model_reasoning_effort="max"',
        '--config',
        'model_context_window=872000',
    ]


@pytest.mark.parametrize(
    ('model', 'window'),
    [('gpt-6.3-astra', ['--config', 'model_context_window=1000000']), ('another', [])],
)
def test_an_entry_with_no_largest_window(
    monkeypatch: pytest.MonkeyPatch, model: str, window: list[str]
) -> None:
    (entry,) = CATALOG['models']
    listed = {**entry, 'slug': model, 'max_context_window': None}
    _, settings = maximum(monkeypatch, {'models': [listed]}, model)
    assert settings == ['--config', 'model_reasoning_effort="max"', *window]
