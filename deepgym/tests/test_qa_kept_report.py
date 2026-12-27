"""A run of QA that could not decide for want of a sandbox replaces no report that decided
something: that one stays, and notes the run."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from deepgym.factory.scaffold import scaffold
from deepgym.qa.report import Outage, QACheck, QAReport, QAStatus, read_report, write_report
from tests.provider_outages import (  # noqa: F401
    DOWN,
    NO_REGISTRY,
    SAID,
    Provider,
    provider_fixture,
    qa,
    reports_fixture,
)
from tests.test_factory import _cli


def _only(folder: Path) -> QAReport:
    (path,) = folder.glob('*.json')
    report = read_report(path)
    assert report is not None
    return report


def test_a_report_stays_and_says_that_the_last_run_could_not_finish(
    tmp_path: Path,
    reports: Path,
    provider: Provider,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gym = scaffold('gym', 'function', tmp_path)
    assert qa(gym) == 0
    passed = _only(reports)
    (listed,) = reports.glob('*.cases.txt')  # It is of that report, so it stays with it.
    capsys.readouterr()

    provider.fails = DOWN
    assert qa(gym) == 2  # by this run, whatever the report before it said
    assert listed.is_file()

    kept, out = _only(reports), capsys.readouterr().out
    assert kept.model_copy(update={'outage': None}) == passed
    assert kept.outage is not None and SAID in kept.outage.why
    assert kept.outage.at > kept.created_at
    (path,) = reports.glob('*.json')
    what = f'pass of {passed.created_at:%Y-%m-%d %H:%M} UTC'
    assert f'Report kept: {path} ({what}), since this run could not decide' in out
    assert 'INCONCLUSIVE' in out and 'Report saved' not in out

    assert qa(gym) == 2
    again = _only(reports)
    assert again.outage is not None and again.outage.at > kept.outage.at
    assert again.created_at == passed.created_at

    provider.fails = None
    assert qa(gym) == 0
    fresh = _only(reports)
    assert fresh.outage is None and fresh.created_at > passed.created_at


def test_json_holds_this_run_and_the_notice_goes_beside_it(
    tmp_path: Path, provider: Provider, capsys: pytest.CaptureFixture[str]
) -> None:
    gym = scaffold('gym', 'function', tmp_path)
    source = (gym / 'verifier.py').read_text()
    paid = source.replace('return result(', 'return result([]) or result(')
    (gym / 'verifier.py').write_text(paid)
    fails = qa(gym)
    provider.fails = DOWN
    capsys.readouterr()

    assert (fails, qa(gym, '--json')) == (1, 2)

    printed = capsys.readouterr()
    (this,) = json.loads(printed.out)
    assert (this['status'], this['outage']['why']) == ('inconclusive', str(DOWN))
    assert 'Report kept: ' in printed.err and ' (fail of 20' in printed.err


def test_without_an_earlier_one_the_outage_is_the_report(
    tmp_path: Path,
    reports: Path,
    provider: Provider,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gym = scaffold('gym', 'function', tmp_path)
    provider.fails = DOWN
    assert qa(gym) == qa(gym) == 2

    report = _only(reports)
    assert report.outage is not None and report.outage.at == report.created_at
    assert [check.name for check in report.checks] == ['reference_passes']
    out = capsys.readouterr().out
    assert out.count('Report saved: ') == 2 and 'Report kept' not in out


def _outage(report: QAReport) -> Outage:
    return Outage(at=report.created_at, why='no answer')


@pytest.mark.parametrize(
    ('statuses', 'stays'),
    [
        (['pass', 'pass'], True),
        (['fail', 'inconclusive'], True),
        (['pass', 'inconclusive'], True),
        # It decided nothing, so there is nothing to keep.
        (['inconclusive', 'skip'], False),
        (['skip'], False),
    ],
)
def test_a_report_stays_if_it_decided_anything(
    statuses: list[QAStatus], stays: bool, reports: Path
) -> None:
    checks = [QACheck(name=f'check_{at}', status=s, details='') for at, s in enumerate(statuses)]
    earlier = QAReport.from_run('gym', checks).model_copy(update={'rules_version': 8})
    lost = QAReport.from_run('gym', [])
    lost = lost.model_copy(update={'outage': _outage(lost)})
    path = write_report(earlier)

    assert write_report(lost) == path

    # It was made under other rules, and still says so.
    noted = earlier.model_copy(update={'outage': lost.outage})
    assert _only(reports) == (noted if stays else lost)


@pytest.mark.parametrize('held', [b'{}', b'\xff\xfe'], ids=['no report', 'no text'])
def test_a_report_that_cannot_be_read_is_replaced(held: bytes, reports: Path) -> None:
    lost = QAReport.from_run('gym', [])
    reports.mkdir()
    (reports / 'gym.json').write_bytes(held)

    write_report(lost.model_copy(update={'outage': _outage(lost)}))

    assert _only(reports).created_at == lost.created_at


def test_a_report_dated_ahead_of_the_clock_stays_too(
    tmp_path: Path, reports: Path, provider: Provider
) -> None:
    """Another machine's clock may have made it. Nor does it need a time zone, if a hand did."""
    gym = scaffold('gym', 'function', tmp_path)
    assert qa(gym) == 0
    (path,) = reports.glob('*.json')
    ahead = datetime.now() + timedelta(days=1)
    path.write_text(_only(reports).model_copy(update={'created_at': ahead}).model_dump_json())

    provider.fails = DOWN
    assert qa(gym) == qa(gym) == 2

    kept = _only(reports)
    assert kept.passed and kept.created_at == ahead and kept.outage is not None


def test_a_kept_pass_approves_nothing(
    tmp_path: Path, provider: Provider, capsys: pytest.CaptureFixture[str]
) -> None:
    gym = scaffold('gym', 'function', tmp_path)
    assert qa(gym) == 0

    provider.fails = DOWN
    code = _cli('qa', str(gym), '--mode', 'local', '--approve', '--by', 'A Reviewer')

    assert code == 2 and not (gym / 'approval.json').exists()
    assert 'Not approved: QA result is inconclusive' in capsys.readouterr().err


@pytest.mark.parametrize(('kind', 'every'), [('function', 3), ('repo-patch', 1), ('multi-turn', 4)])
def test_an_outage_replaces_no_report_whenever_it_begins(
    kind: str, every: int, tmp_path: Path, reports: Path, provider: Provider
) -> None:
    """Whichever run is the first without a sandbox, one of a must_zero control or its starting
    state too, that is asked about once, and no other run is made."""
    gym = scaffold('gym', kind, tmp_path)
    assert qa(gym) == 0
    passed, runs = _only(reports), provider.requests

    for judged in range(0, runs, every):
        provider.requests = provider.asked = 0
        provider.fails, provider.after = DOWN, judged
        assert (qa(gym), provider.asked) == (2, 1), judged
        kept = _only(reports)
        assert kept.model_copy(update={'outage': None}) == passed, judged
        assert kept.outage is not None and kept.outage.why == str(DOWN)
        provider.fails = None


def test_a_registry_that_does_not_answer_is_no_ones_fault_either(
    tmp_path: Path, reports: Path, provider: Provider, capsys: pytest.CaptureFixture[str]
) -> None:
    """Docker answers, so the next gym is run: its image may be on this machine. A single lost
    answer is made up for."""
    gyms = [scaffold(name, 'function', tmp_path) for name in 'ab']
    assert qa(*gyms) == 0
    provider.gyms = {'a': [NO_REGISTRY] * 100, 'b': [NO_REGISTRY]}

    assert qa(*gyms) == 2

    kept, fresh = (read_report(path) for path in sorted(reports.glob('*.json')))
    assert kept is not None and kept.passed and kept.outage is not None
    assert kept.outage.why == str(NO_REGISTRY)
    assert fresh is not None and fresh.passed and fresh.outage is None
    out = capsys.readouterr().out
    assert out.count('Report kept: ') == 1 and 'Not run' not in out
