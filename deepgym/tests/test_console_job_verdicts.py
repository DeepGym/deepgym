"""Console job totals: partial episodes counted apart from failed ones, and episodes without a
verdict left out."""

from pathlib import Path

import pytest

from deepgym.console.job_store import EpisodeKey, JobStore
from deepgym.console.schemas import JobCreate
from deepgym.models import RunResult
from deepgym.traces.schema import sum_usage
from tests.console_client import make_client
from tests.test_console_compare import _result
from tests.trace_samples import graded_trace


class TestTotals:
    def test_totals_split_partial_from_failed_and_leave_out_episodes_without_a_verdict(
        self, tmp_path: Path
    ) -> None:
        store = JobStore(tmp_path / 'console.db')
        job_id = _mixed_job(store)

        detail = store.get(job_id)
        (listed,) = store.page(0, None).jobs

        # Judged: 2 passed, 2 partial, 2 failed. The 4 without a verdict are left out; the
        # running and the queued one are the job's progress.
        for totals in (detail, listed):
            assert (totals.episode_count, totals.running, totals.queued) == (8, 1, 1)
            assert (totals.finished, totals.judged, totals.passed, totals.partial) == (6, 6, 2, 2)
        coin = [e.repeat for e in detail.episodes if e.environment == 'coin_change']
        assert (len(detail.episodes), coin) == (8, [0, 5])
        two_sum, coin_change = detail.environment_stats
        assert (two_sum.episode_count, two_sum.partial) == (6, 1)
        assert (coin_change.episode_count, coin_change.partial) == (2, 1)

    def test_totals_leave_out_zeros_a_sandbox_death_can_cause(self, tmp_path: Path) -> None:
        store = JobStore(tmp_path / 'console.db')
        spec = JobCreate(
            environments=['two_sum', 'coin_change'], agent='anthropic-completion', model='m'
        )
        job = store.create(spec.model_copy(update={'repeats': 2}), 'local')
        died = _result(0.0, error_type='policy_sandbox_failure')  # judged 0, yet maybe not its own
        for environment, repeat, outcome in [
            ('two_sum', 0, _result(1.0)),
            ('two_sum', 1, died),
            ('coin_change', 0, died),
            ('coin_change', 1, 'provider_error'),
        ]:
            key = EpisodeKey(job.id, environment, repeat)
            store.claim(key)
            if isinstance(outcome, RunResult):
                store.complete(key, outcome, 'completed', None, 1.0)
            else:
                store.fail(key, outcome, 'boom', 1.0)

        detail = store.get(job.id)
        (listed,) = store.page(0, None).jobs

        for totals in (detail, listed):
            assert (totals.episode_count, totals.finished, totals.judged) == (1, 1, 1)
            assert (totals.passed, totals.mean_score) == (1, 1.0)
        assert [(e.environment, e.repeat) for e in detail.episodes] == [('two_sum', 0)]
        # coin_change ran only episodes the UI leaves out, so it has no row.
        assert [row.environment for row in detail.environment_stats] == ['two_sum']

    def test_the_bill_counts_only_the_episodes_the_ui_shows(self, tmp_path: Path) -> None:
        """So the figures on a page add up: an episode left out is out of the bill too, a call
        it lost the usage of included. Its trace still holds what it spent."""
        store = JobStore(tmp_path / 'console.db')
        spec = JobCreate(
            environments=['two_sum'], agent='anthropic-completion', model='m', repeats=2
        )
        job_id = store.create(spec, 'local').id
        graded, failed = (EpisodeKey(job_id, 'two_sum', repeat) for repeat in (0, 1))
        priced = graded_trace()
        cut = priced.model_copy(update={'usage_complete': False})  # a call's usage was lost
        for key, trace in ((graded, priced), (failed, cut)):
            store.claim(key)
            store.record_totals(key, trace)
        store.complete(graded, priced.result, 'completed', None, 1.0)
        store.fail(failed, 'provider_error', 'model unreachable', 1.0)

        job, (listed,) = store.get(job_id), store.page(0, None).jobs

        usage, cost = sum_usage([(priced.usage, priced.cost_usd)])
        whole = (usage, pytest.approx(cost), True)  # the graded episode's bill, nothing missing
        (stats,) = job.environment_stats
        assert (job.episode_count, len(job.episodes), stats.episode_count) == (1, 1, 1)
        for bill in (job, listed, stats):
            assert (bill.usage, bill.cost_usd, bill.usage_complete) == whole

    def test_the_totals_sent_leave_out_what_a_restart_fails(
        self, tmp_path: Path, keys: None
    ) -> None:
        job_id = _mixed_job(JobStore(tmp_path / 'console.db'))

        with make_client(tmp_path) as client:  # a restart fails the two left unfinished
            sent = client.get(f'/api/jobs/{job_id}').json()
            (listed,) = client.get('/api/jobs').json()['jobs']

        # Failed without a verdict, they are left out as the 4 before them were. The fields
        # for episodes without one are still sent, 0 and empty, for clients that read them.
        shown = {'episode_count': 6, 'judged': 6, 'partial': 2}
        for totals in (sent, listed):
            assert totals | shown | {'no_verdict': 0, 'no_verdict_reasons': []} == totals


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
