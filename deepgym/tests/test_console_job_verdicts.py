"""Console job totals: partial episodes counted apart from failed ones, and why each
episode without a verdict has none."""

from pathlib import Path

from deepgym.console.job_store import EpisodeKey, JobStore
from deepgym.console.schemas import ErrorTypeCount, JobCreate
from deepgym.models import RunResult
from tests.console_client import make_client
from tests.test_console_compare import _result


class TestTotals:
    def test_totals_split_partial_from_failed_and_count_why_there_is_no_verdict(
        self, tmp_path: Path
    ) -> None:
        store = JobStore(tmp_path / 'console.db')
        job_id = _mixed_job(store)

        detail = store.get(job_id)
        (listed,) = store.page(0, None).jobs

        # Judged: 2 passed, 2 partial, 2 failed. The 4 without a verdict are in neither.
        reasons = [
            ErrorTypeCount(error_type='sandbox_error', count=2),
            ErrorTypeCount(error_type='provider_error', count=1),
            ErrorTypeCount(error_type='verifier_error', count=1),
        ]
        for totals in (detail, listed):
            assert (totals.judged, totals.passed, totals.partial) == (6, 2, 2)
            assert totals.no_verdict == sum(reason.count for reason in reasons)
            assert totals.no_verdict_reasons == reasons
        two_sum, coin_change = detail.environment_stats
        assert (two_sum.partial, two_sum.no_verdict_reasons) == (1, [])
        assert (coin_change.partial, coin_change.no_verdict_reasons) == (1, reasons)

    def test_no_verdict_reasons_are_sent_most_frequent_first_then_by_name(
        self, tmp_path: Path, keys: None
    ) -> None:
        job_id = _mixed_job(JobStore(tmp_path / 'console.db'))

        with make_client(tmp_path) as client:  # a restart fails the two left unfinished
            sent = client.get(f'/api/jobs/{job_id}').json()
            (listed,) = client.get('/api/jobs').json()['jobs']

        reasons = [
            {'error_type': 'interrupted', 'count': 2},
            {'error_type': 'sandbox_error', 'count': 2},
            {'error_type': 'provider_error', 'count': 1},
            {'error_type': 'verifier_error', 'count': 1},
        ]
        assert (sent['partial'], listed['partial']) == (2, 2)
        assert sent['no_verdict_reasons'] == reasons
        assert listed['no_verdict_reasons'] == reasons

    def test_an_odd_error_type_is_counted_under_its_exact_text(self, tmp_path: Path) -> None:
        store = JobStore(tmp_path / 'console.db')
        spec = JobCreate(environments=['two_sum'], agent='anthropic-completion', model='m')
        job = store.create(spec, 'local')
        key = EpisodeKey(job.id, 'two_sum', 0)
        odd = 'no "tests", found\\here'
        store.claim(key)
        # A grade's made-up error type is stored redacted, so the odd text comes in as a
        # failure's, which is stored as given (as an older version stored a grade's).
        store.fail(key, odd, 'boom', 1.0)

        assert (job.partial, job.no_verdict_reasons) == (0, [])  # as queued: nothing finished
        assert store.get(job.id).no_verdict_reasons == [ErrorTypeCount(error_type=odd, count=1)]


def _mixed_job(store: JobStore) -> str:
    """Queue two environments six times each and end ten of the episodes: a grade completes
    one, an error type fails it. One stays running and one queued.

    Returns:
        The job's id.
    """
    outcomes: dict[str, list[RunResult | str]] = {
        'two_sum': [
            _result(1.0),
            _result(0.6, passed=True),  # passed below a full score: a pass, not partial
            _result(0.5),
            _result(0.0),
            _result(0.0, error_type='solution_timeout'),  # the model's fault: judged
            'running',
        ],
        'coin_change': [
            _result(0.25),
            _result(0.5, error_type='verifier_error'),  # scored, yet no verdict
            'sandbox_error',
            'sandbox_error',
            'provider_error',
            'queued',
        ],
    }
    spec = JobCreate(
        environments=list(outcomes), agent='anthropic-completion', model='m', repeats=6
    )
    job = store.create(spec, 'local')
    for environment, results in outcomes.items():
        for repeat, result in enumerate(results):
            key = EpisodeKey(job.id, environment, repeat)
            if result == 'queued':
                continue
            store.claim(key)
            if isinstance(result, RunResult):
                store.complete(key, result, 'completed', None, 1.0)
            elif result != 'running':
                store.fail(key, result, 'boom', 1.0)
    return job.id
