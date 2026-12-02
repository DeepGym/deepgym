"""Execute the leave-one-out example that trainers copy from the reward contract."""

from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize(
    ('scores', 'expected'),
    [
        ([1.0, None, 0.0], [1.0, None, -1.0]),
        ([0.25, 1.0, None, 0.25], [-0.375, 0.75, None, -0.375]),
        ([None, 1.0], [None, None]),
        ([None, None], [None, None]),
        ([], []),
    ],
)
def test_documented_advantages(scores: list[float | None], expected: list[float | None]) -> None:
    doc = Path(__file__).resolve().parents[1] / 'docs/training/reward-contract.md'
    example = doc.read_text(encoding='utf-8').rsplit('```python\n', 1)[1].split('```', 1)[0]
    results = [SimpleNamespace(has_verdict=s is not None, score=s or 0.0) for s in scores]
    dg = SimpleNamespace(run_batch=lambda *args, **kwargs: SimpleNamespace(results=results))
    scope = {'dg': dg, 'env': None, 'solutions': []}
    exec(compile(example, str(doc), 'exec'), scope)
    assert scope['advantages'] == expected
