"""What a build gives of a check that it has made already."""

from __future__ import annotations

import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import pytest

from deepgym.factory.builder_checks import Checks
from deepgym.factory.builder_gate import gate_build
from deepgym.factory.scaffold import scaffold
from deepgym.qa import QACheck, QAReport
from tests.build_records import a_report


def test_the_checks_that_run_nothing_are_made_again() -> None:
    def check(name: str, details: str) -> QACheck:
        return QACheck(name=name, status='pass', details=details)

    checks = Checks('docker')
    old = QAReport.from_run('g', [check('files', 'old'), check('controls', 'old')])
    checks.asked('its files', old.checks[:1], lambda: old)

    now = [check('files', 'new'), check('more', 'new')]
    report = checks.last('deepgym qa', 'its files', now, lambda: a_report('fail'))

    assert [(c.name, c.details) for c in report.checks] == [
        ('files', 'new'),
        ('controls', 'old'),
        ('more', 'new'),
    ]
    assert report.created_at == old.created_at


def _runs_another_again(checks: Checks) -> bool:
    """Whether the last check runs of a gym that the agent has changed since and that has passed."""
    passed, ran = a_report('pass'), []
    checks.asked('after', [], lambda: passed)
    checks.last('deepgym qa', 'after', [], lambda: ran.append('again') or passed)
    return bool(ran)


@pytest.mark.parametrize('status', ['pass', 'fail'])
@pytest.mark.parametrize('unsteady', [True, False])
def test_an_answer_that_did_not_always_score_the_same_makes_the_last_check_run(
    unsteady: bool, status: str
) -> None:
    """Chance can pass the next gym too."""
    checks = Checks('docker')
    shaky = QACheck(name='controls', status=status, details='', unsteady=unsteady)
    checks.asked('before', [], lambda: QAReport.from_run('g', [shaky]))

    assert _runs_another_again(checks) == unsteady


@pytest.mark.parametrize('marks', ['random.random() / 2', '0.25'], ids=['by chance', 'the same'])
def test_the_gate_tells_of_such_an_answer(marks: str, tmp_path: Path) -> None:
    gym = scaffold('shaky', 'function', tmp_path)
    (tmp_path / 'SOURCE.md').write_text('A fix and its parent revision.')
    verifier = (gym / 'verifier.py').read_text()
    some = verifier.replace('1.0 if solved else 0.0', f'1.0 if solved else {marks}')
    (gym / 'verifier.py').write_text(
        some.replace('\nfrom variants', '\nimport random\nfrom variants')
    )
    checks = Checks('docker')

    gate_build(gym, 'local', tmp_path / 'SOURCE.md', runs=checks.asked)

    assert _runs_another_again(checks) == ('random' in marks)


@pytest.fixture
def _three_hours_ahead(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    with monkeypatch.context() as here:
        here.setenv('TZ', 'HERE-3')
        time.tzset()
        yield
    time.tzset()


@pytest.mark.usefixtures('_three_hours_ahead')
def test_the_line_has_the_time_of_this_machine(capsys: pytest.CaptureFixture[str]) -> None:
    at = datetime(2027, 1, 1, 12, 30, tzinfo=timezone.utc)
    checks, report = Checks('docker'), a_report('pass').model_copy(update={'created_at': at})
    checks.asked('its files', [], lambda: report)

    checks.last('deepgym qa', 'its files', [], lambda: report)

    assert ' exactly these files at 15:30, ' in capsys.readouterr().out
