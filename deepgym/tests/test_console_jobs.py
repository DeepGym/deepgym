"""Console jobs: validation, real local sessions and grading, traces, cancel and paging.

No provider is called: the SDKs answer from in-memory transports, or a fake agent drives
the session. Keys are fakes set for the test.
"""

import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import tests.agents.test_cli as cli_fixtures
import tests.conftest as fixtures
from deepgym.agents.base import AgentResult, Budget
from deepgym.agents.completion import Reply
from deepgym.console import job_runner
from deepgym.console.job_store import EpisodeKey, JobStore
from deepgym.console.schemas import MAX_JOB_EPISODES, JobCreate
from deepgym.dataset import DatasetSpec, build_dataset, verify_dataset, write_dataset
from deepgym.models import Action, MultiTurnEnvironment, Observation
from deepgym.registry import load_environment
from deepgym.session import Session
from deepgym.traces import AgentMeta, Usage, load_trace, traces_dir
from deepgym.traces.completion import single_turn_prompt
from tests.console_client import make_client
from tests.console_jobs_support import serve_env, start_job, wait_job
from tests.harbor_cli_support import StandIn, _task, cli_service  # noqa: F401
from tests.http_app import App, app_env
from tests.sdk_stubs import FAKE_KEY, anthropic_sse, anthropic_tool_sse, install, openai_sse
from tests.test_screen_runner import step_times

PASSES = 'import json\nprint(json.dumps({"score": 1.0, "passed": True}))'
SORTING = (fixtures.SORTING_DIR / 'reference_solution.py').read_text(encoding='utf-8')
CLI_JOB = {'agent': 'claude-code', 'model': 'claude-test', 'max_seconds': 60,
           'allow_model_credentials': True}  # fmt: skip
NO_TOTALS = {'steps': None, 'usage': None, 'cost_usd': None, 'usage_complete': None}
"""What an episode row shows when it kept nothing of what its trace counted."""


@pytest.mark.parametrize(('kind', 'binary'), [('claude-code', 'claude'), ('codex', 'codex')])
def test_console_cli_trace_keeps_all_nested_events(
    service: StandIn,
    tmp_path: Path,
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    binary: str,
) -> None:
    env = _task(tmp_path)
    monkeypatch.setattr('deepgym.console.jobs.load_or_404', lambda name: env)
    job = start_job(
        client,
        environments=['imported'],
        mode='e2b',
        agent=kind,
        model='fixture-model',
        max_seconds=600,
        host_relay=True,
    )
    (episode,) = wait_job(client, job['id'])['episodes']
    trace = load_trace(traces_dir() / f'{episode["trace_id"]}.jsonl')
    assert trace.has_verdict and trace.result.passed
    assert trace.provenance.harbor and trace.provenance.harbor.model_dump(exclude_none=True) == {
        'agent_user': 'root',
        'agent_network': False,
        'process_context': 'vm',
    }
    assert trace.to_trajectory().harbor == trace.provenance.harbor
    directory = tmp_path / 'export'
    dataset = build_dataset([trace], DatasetSpec())
    digest = write_dataset(dataset, directory, name='synthetic', version='1')
    manifest = verify_dataset(directory, sha256=digest)
    assert manifest.entries[trace.trace_id].harbor == trace.provenance.harbor
    entry = json.loads((directory / 'manifest.json').read_text())['entries'][trace.trace_id]
    assert entry['harbor']['process_context'] == 'vm'
    (step,) = trace.steps
    assert step.action.action_type == 'cli' and step.action.events == tuple(
        cli_fixtures.stream(binary)
    )
    assert (
        service.config['argv'][-1] == env.task and service.agent.deleted and service.grader.deleted
    )


@pytest.mark.parametrize('mixed', [False, True])
def test_console_refuses_harbor_keys(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mixed: bool,
    service: StandIn,
) -> None:
    env = _task(tmp_path)
    plain = MultiTurnEnvironment(task='stand-in', cli_provider_egress=True)
    monkeypatch.setattr(
        'deepgym.console.jobs.load_or_404', lambda name: env if name == 'imported' else plain
    )
    response = client.post(
        '/api/jobs',
        json={
            'mode': 'e2b',
            'agent': 'codex',
            'model': 'fixture-model',
            'environments': ['plain', 'imported'] if mixed else ['imported'],
            'max_seconds': 600,
            'allow_model_credentials': True,
        },
    )
    assert response.status_code == 400
    assert 'host_relay' in response.json()['detail']


def test_modal_cli_job_is_not_queued(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, service: StandIn
) -> None:
    monkeypatch.setattr('deepgym.core.check_provider', lambda name: None)
    env = _task(tmp_path)
    monkeypatch.setattr('deepgym.console.jobs.load_or_404', lambda name: env)
    response = client.post(
        '/api/jobs',
        json={
            'mode': 'modal',
            'agent': 'codex',
            'model': 'fixture-model',
            'environments': ['imported'],
            'max_seconds': 600,
            'host_relay': True,
        },
    )
    assert response.status_code == 400 and 'E2B' in response.json()['detail']
    assert not service.opened


class TestProviders:
    def test_keys_present_are_reported_but_never_sent(self, client: TestClient) -> None:
        response = client.get('/api/jobs/providers')

        assert FAKE_KEY not in response.text
        body = response.json()
        assert {p['provider']: p['key_set'] for p in body['providers']} == {
            'anthropic': True,
            'openai': True,
        }
        agents = {agent['kind']: agent for agent in body['agents']}
        assert agents['anthropic-completion']['env_kind'] == 'single-turn'
        assert agents['openai-computer']['env_kind'] == 'computer-use'
        assert agents['codex'] == agents['codex'] | {'cli': True, 'unavailable': None}
        assert all(agent['unavailable'] is None for agent in agents.values())

    def test_missing_key_makes_its_agents_unavailable(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv('OPENAI_API_KEY')

        agents = client.get('/api/jobs/providers').json()['agents']

        missing = {agent['kind'] for agent in agents if agent['unavailable']}
        assert missing == {'openai-completion', 'openai-tool', 'codex', 'openai-computer'}
        reasons = {agent['unavailable'] for agent in agents} - {None}
        assert reasons == {'OPENAI_API_KEY is not set'}


class TestValidation:
    @pytest.mark.parametrize(
        'body',
        [{'environments': ['two_sum'], 'agent': 'nope', 'model': 'm'},
         {'environments': ['two_sum'], 'agent': 'anthropic-completion', 'model': 'a model'},
         {'environments': [], 'agent': 'anthropic-completion', 'model': 'm'},
         {'environments': ['two_sum', 'two_sum'], 'agent': 'anthropic-completion', 'model': 'm'},
         {'environments': ['two_sum'], 'agent': 'anthropic-completion', 'model': 'm',
          'repeats': 0},
         {'environments': ['two_sum'], 'agent': 'anthropic-completion', 'model': 'm',
          'repeats': 2**63},  # SQLite, which stores it, holds integers up to 2**63 - 1.
         {'environments': ['two_sum'], 'agent': 'anthropic-completion', 'model': 'm',
          'max_seconds': 30},
         {'environments': ['x'], **CLI_JOB, 'max_seconds': None},
         {'environments': ['x'], **CLI_JOB, 'allow_model_credentials': False}],
    )  # fmt: skip
    def test_invalid_requests_are_refused(self, client: TestClient, body: dict) -> None:
        assert client.post('/api/jobs', json=body).status_code == 422
        assert client.get('/api/jobs').json() == {'jobs': [], 'total': 0}

    @pytest.mark.parametrize(
        ('environments', 'repeats'),
        [(['two_sum'], MAX_JOB_EPISODES + 1),
         (['two_sum', 'coin_change'], MAX_JOB_EPISODES // 2 + 1),  # the two multiplied
         (['two_sum'], 2**63 - 1),
         (['two_sum'], 10**30)],  # more than SQLite can hold
    )  # fmt: skip
    def test_a_job_of_too_many_episodes_is_refused_with_the_limit(
        self, environments: list[str], repeats: int
    ) -> None:
        said = f'{len(environments) * repeats} episodes.*a job has at most {MAX_JOB_EPISODES}'

        with pytest.raises(ValidationError, match=said):
            JobCreate(
                environments=environments,
                agent='anthropic-completion',
                model='m',
                repeats=repeats,
            )

    def test_the_episode_limit_is_the_most_a_job_may_have(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv('ANTHROPIC_API_KEY')  # so no job starts, whatever the limit lets by
        body = {'environments': ['two_sum'], 'agent': 'anthropic-completion', 'model': 'm'}

        over = client.post('/api/jobs', json={**body, 'repeats': MAX_JOB_EPISODES + 1})
        at_limit = client.post('/api/jobs', json={**body, 'repeats': MAX_JOB_EPISODES})

        assert over.status_code == 422
        assert f'a job has at most {MAX_JOB_EPISODES}' in over.json()['detail'][0]['msg']
        # The limit itself is a valid job: only the missing key refuses it.
        assert (at_limit.status_code, at_limit.json()['detail']) == (
            400,
            'ANTHROPIC_API_KEY is not set',
        )
        assert client.get('/api/jobs').json() == {'jobs': [], 'total': 0}

    @pytest.mark.parametrize(
        ('body', 'code', 'detail'),
        [({'environments': ['no_such_env'], 'agent': 'anthropic-completion'}, 404, 'no_such_env'),
         ({'environments': ['two_sum'], 'agent': 'anthropic-computer'}, 400,
          'two_sum is single-turn; Anthropic computer use runs computer-use environments'),
         ({'environments': ['signup_form'], 'agent': 'openai-completion'}, 400,
          'signup_form is computer-use')],
    )  # fmt: skip
    def test_unknown_or_unfit_environments_are_refused(
        self, client: TestClient, body: dict, code: int, detail: str
    ) -> None:
        response = client.post('/api/jobs', json={**body, 'model': 'm'})

        assert response.status_code == code
        assert detail in response.json()['detail']
        assert client.get('/api/jobs').json()['total'] == 0

    def test_session_agents_need_what_they_drive(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        serve_env(monkeypatch, MultiTurnEnvironment(task='t'))

        tools = client.post(
            '/api/jobs', json={'environments': ['shell'], 'agent': 'openai-tool', 'model': 'm'}
        )
        cli = client.post('/api/jobs', json={'environments': ['shell'], **CLI_JOB})

        assert tools.json()['detail'] == 'shell declares no API tools for OpenAI API tools'
        assert cli.json()['detail'] == (
            'shell does not allow CLI provider egress, which Claude Code CLI needs'
        )

    def test_unset_key_is_refused(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv('ANTHROPIC_API_KEY')
        body = {'environments': ['two_sum'], 'agent': 'anthropic-completion', 'model': 'm'}

        response = client.post('/api/jobs', json=body)

        assert response.status_code == 400
        assert response.json()['detail'] == 'ANTHROPIC_API_KEY is not set'

    def test_local_model_output_needs_allow_local_exec(self, tmp_path: Path, keys: None) -> None:
        body = {'environments': ['two_sum'], 'agent': 'anthropic-completion', 'model': 'm'}
        with make_client(tmp_path) as client:
            response = client.post('/api/jobs', json=body)

        assert response.status_code == 400
        assert '--allow-local-exec' in response.json()['detail']

    def test_unknown_job_is_404(self, client: TestClient) -> None:
        assert client.get('/api/jobs/nope').status_code == 404
        assert client.post('/api/jobs/nope/cancel', json={}).status_code == 404


class TestSingleTurn:
    def test_saved_trace_keeps_provider_token_breakdown(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        usage = {
            'input_tokens': 20,
            'output_tokens': 8,
            'input_tokens_details': {'cached_tokens': 7},
            'output_tokens_details': {'reasoning_tokens': 3},
        }
        answer = Reply(
            text=SORTING,
            response={'usage': usage},
            stop_reason='completed',
            termination='completed',
        )
        monkeypatch.setattr(job_runner, 'reply', lambda spec, prompt: answer)
        job = start_job(
            client, environments=['python_sorting'], agent='openai-completion', model='m'
        )
        (episode,) = wait_job(client, job['id'])['episodes']
        trace = load_trace(traces_dir() / f'{episode["trace_id"]}.jsonl')
        (step,) = trace.steps
        expected = Usage(input_tokens=13, output_tokens=8, cache_read_tokens=7, reasoning_tokens=3)
        assert (step.usage, trace.usage, trace.usage_complete) == (expected, expected, True)

    def test_whole_replies_are_graded_and_traced(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reply = f'Here it is:\n```python\n{SORTING}```\n'
        sent = install(monkeypatch, 'anthropic', 200, anthropic_sse(reply))

        job = start_job(
            client,
            environments=['python_sorting'],
            agent='anthropic-completion',
            model='claude-test',
            repeats=2,
        )
        done = wait_job(client, job['id'])

        assert len(sent) == 2
        assert done | {'judged': 2, 'passed': 2, 'no_verdict': 0, 'pass_at_1': 1.0} == done
        assert done['mean_score'] == 1.0
        assert [(e['repeat'], e['status'], e['passed']) for e in done['episodes']] == [
            (0, 'completed', True),
            (1, 'completed', True),
        ]
        trace_ids = {episode['trace_id'] for episode in done['episodes']}
        assert len(trace_ids) == 2
        trace = load_trace(traces_dir() / f'{trace_ids.pop()}.jsonl')
        assert trace.provenance.agent == AgentMeta(name='anthropic-completion', model='claude-test')
        assert trace.provenance.env.name == 'python_sorting'
        (step,) = trace.steps
        prompt = single_turn_prompt(load_environment('python_sorting'))
        assert [m.role for m in step.messages] == ['user', 'assistant']
        # The trace keeps the prompt the model was sent: the task, then which block is graded.
        assert step.messages[0].content == prompt
        assert sent[0]['body']['messages'] == [{'role': 'user', 'content': prompt}]
        assert json.loads(step.messages[1].content)['content'][0]['text'] == reply
        assert step.action.content == SORTING and step.applied
        assert trace.has_verdict and trace.result.passed
        # The reply's own usage, as the stream reported it: whole, so the totals are too.
        assert step.usage == Usage(input_tokens=10, output_tokens=5)
        assert (trace.usage, trace.usage_complete) == (step.usage, True)
        # The step is the grading run: it begins and ends inside the trace.
        assert step.duration_ms > 0 and step_times(trace) == sorted(step_times(trace))

    def test_a_cut_off_reply_is_recorded_as_such_and_never_graded(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        install(monkeypatch, 'anthropic', 200, anthropic_sse(f'```python\n{SORTING}', 'max_tokens'))

        job = start_job(
            client, environments=['python_sorting'], agent='anthropic-completion', model='m'
        )
        (episode,) = wait_job(client, job['id'])['episodes']

        assert episode | {'termination': 'output_limit', 'has_verdict': True, 'passed': False} == (
            episode
        )
        assert episode['score'] == 0.0
        trace = load_trace(traces_dir() / f'{episode["trace_id"]}.jsonl')
        (step,) = trace.steps
        assert not step.applied and step.error == 'Reply stopped: max_tokens'
        assert SORTING in json.loads(step.messages[1].content)['content'][0]['text']
        assert trace.result.truncated
        assert trace.result.output == 'Not graded: Reply stopped: max_tokens'
        assert step.duration_ms == 0 and step_times(trace) == sorted(step_times(trace))

    def test_the_trace_of_a_job_episode_says_why_its_agent_stopped(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        install(monkeypatch, 'anthropic', 200, anthropic_sse(f'```python\n{SORTING}', 'max_tokens'))
        install(monkeypatch, 'openai', 200, openai_sse(f'```python\n{SORTING}```'))
        reasons = {}
        for provider, termination in (('anthropic', 'output_limit'), ('openai', 'completed')):
            agent = f'{provider}-completion'
            job = start_job(client, environments=['python_sorting'], agent=agent, model='m')
            (episode,) = wait_job(client, job['id'])['episodes']
            reasons[episode['trace_id']] = (job['id'], termination)

        details = {trace_id: client.get(f'/api/traces/{trace_id}').json() for trace_id in reasons}
        found = {
            trace_id: (detail['job']['id'], detail['termination'])
            for trace_id, detail in details.items()
        }

        assert found == reasons  # Each trace has its own episode's job and reason.

    def test_a_reply_cut_off_mid_stream_keeps_its_partial_usage_marked_incomplete(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        install(monkeypatch, 'anthropic', 200, anthropic_sse(SORTING, finished=False))

        job = start_job(
            client, environments=['python_sorting'], agent='anthropic-completion', model='m'
        )
        (episode,) = wait_job(client, job['id'])['episodes']

        trace = load_trace(traces_dir() / f'{episode["trace_id"]}.jsonl')
        (step,) = trace.steps
        assert step.usage is not None and step.usage.input_tokens == 10
        assert trace.usage_complete is False and trace.cost_usd is None

    def test_openai_reply_usage_is_on_its_step(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        install(monkeypatch, 'openai', 200, openai_sse(f'```python\n{SORTING}```'))

        job = start_job(
            client, environments=['python_sorting'], agent='openai-completion', model='m'
        )
        (episode,) = wait_job(client, job['id'])['episodes']

        trace = load_trace(traces_dir() / f'{episode["trace_id"]}.jsonl')
        assert trace.steps[0].usage == Usage(input_tokens=10, output_tokens=5)
        assert trace.usage_complete is True

    def test_an_openai_reply_stopped_at_its_output_limit_reports_its_whole_usage(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """OpenAI ends such a response itself, as ``incomplete``, with all its usage; only
        a stream that never finished leaves part of the usage unknown."""
        cut_off = openai_sse(f'```python\n{SORTING}', 'incomplete', 'max_output_tokens')
        install(monkeypatch, 'openai', 200, cut_off)

        job = start_job(
            client, environments=['python_sorting'], agent='openai-completion', model='m'
        )
        (episode,) = wait_job(client, job['id'])['episodes']

        trace = load_trace(traces_dir() / f'{episode["trace_id"]}.jsonl')
        assert (episode['termination'], episode['passed']) == ('output_limit', False)
        assert trace.steps[0].usage == Usage(input_tokens=10, output_tokens=5)
        assert trace.usage_complete is True

    def test_a_provider_failure_is_no_verdict(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        error = {'type': 'error', 'error': {'type': 'overloaded_error', 'message': 'busy'}}
        install(monkeypatch, 'anthropic', 529, json.dumps(error).encode())

        job = start_job(client, environments=['two_sum'], agent='anthropic-completion', model='m')
        done = wait_job(client, job['id'])

        (episode,) = done['episodes']
        no_verdict = {'termination': 'provider_error', 'error_type': 'provider_error'}
        assert episode | no_verdict == episode
        assert episode['has_verdict'] is False and episode['score'] is None
        assert done | {'judged': 0, 'no_verdict': 1, 'pass_at_1': None, 'mean_score': None} == done
        trace = load_trace(traces_dir() / f'{episode["trace_id"]}.jsonl')
        assert trace.steps == () and not trace.has_verdict
        # A request that got no reply reported no usage: unknown, never 0.
        assert (trace.usage, trace.usage_complete) == (None, False)
        assert episode | {'steps': 0, 'usage': None, 'usage_complete': False} == episode
        assert done | {'usage': None, 'cost_usd': None, 'usage_complete': False} == done

    def test_the_traces_of_a_job_name_it_and_are_listed_by_it(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        install(monkeypatch, 'anthropic', 200, anthropic_sse(f'```python\n{SORTING}```'))
        job = {'environments': ['python_sorting'], 'agent': 'anthropic-completion', 'model': 'm'}
        nightly = start_job(client, name='nightly', repeats=2, **job)
        unnamed = start_job(client, **job)
        written = {
            started['id']: {e['trace_id'] for e in wait_job(client, started['id'])['episodes']}
            for started in (nightly, unnamed)
        }

        rows = client.get('/api/traces').json()['traces']
        of_nightly = client.get('/api/traces', params={'job_id': nightly['id']}).json()['traces']

        assert {row['trace_id']: row['job'] for row in rows} == {
            trace_id: {'id': started['id'], 'name': started['name']}
            for started in (nightly, unnamed)
            for trace_id in written[started['id']]
        }
        assert (nightly['name'], unnamed['name'], len(rows)) == ('nightly', '', 3)
        assert {row['trace_id'] for row in of_nightly} == written[nightly['id']]


class TestSessions:
    def test_tool_harness_runs_a_traced_local_session(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch, app: App
    ) -> None:
        serve_env(monkeypatch, app_env(app.url, name='triage', final_verifier_code=PASSES))
        install(monkeypatch, 'anthropic', 200, anthropic_tool_sse('done', {}))

        job = start_job(
            client, environments=['triage'], agent='anthropic-tool', model='claude-test'
        )
        (episode,) = wait_job(client, job['id'])['episodes']

        assert episode | {'termination': 'completed', 'passed': True, 'score': 1.0} == episode
        trace = load_trace(traces_dir() / f'{episode["trace_id"]}.jsonl')
        # The stand-in reply names the model 'test': the trace records who answered.
        answered = AgentMeta(name='anthropic-tool', model='claude-test', served_models=('test',))
        assert trace.provenance.agent == answered
        assert [step.action.action_type for step in trace.steps] == ['done']
        assert trace.has_verdict and trace.result.passed

    def test_concurrency_is_bounded_and_cancel_skips_queued_episodes(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = BlockingAgent()
        monkeypatch.setattr(job_runner, 'build_agent', lambda spec: agent)
        serve_env(monkeypatch, _cli_env())

        job = start_job(client, environments=['shell'], **CLI_JOB, repeats=6)
        _wait_until(lambda: agent.started == 4)
        time.sleep(0.2)  # a fifth episode would start now if the pool allowed it
        cancelled = client.post(f'/api/jobs/{job["id"]}/cancel', json={}).json()
        agent.release.set()
        done = wait_job(client, job['id'], until='cancelled')

        assert agent.started == 4 and agent.most_at_once == 4
        assert cancelled | {'status': 'cancelling', 'running': 4, 'cancelled': 2} == cancelled
        statuses = [episode['status'] for episode in done['episodes']]
        assert sorted(statuses) == ['cancelled'] * 2 + ['completed'] * 4
        assert done | {'judged': 4, 'passed': 4, 'pass_at_1': 1.0} == done
        assert agent.budgets == [Budget(max_turns=None, max_seconds=60)] * 4
        for episode in done['episodes']:
            if episode['status'] == 'completed':
                trace = load_trace(traces_dir() / f'{episode["trace_id"]}.jsonl')
                assert trace.provenance.agent == AgentMeta(name='claude-code', model='claude-test')

    def test_a_failed_setup_fails_the_episode_with_no_verdict(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        serve_env(monkeypatch, _cli_env(setup_script='exit 3'))

        job = start_job(client, environments=['shell'], **CLI_JOB)
        done = wait_job(client, job['id'])

        (episode,) = done['episodes']
        assert episode['status'] == 'failed' and episode['has_verdict'] is False
        assert 'Setup script' in episode['error']
        assert done['no_verdict'] == 1
        trace = load_trace(traces_dir() / f'{episode["trace_id"]}.jsonl')
        assert 'Setup script' in trace.error
        # No model was called before the setup failed, so nothing is missing from the usage.
        assert episode | {'steps': 0, 'usage': None, 'usage_complete': True} == episode
        assert done | {'usage': None, 'usage_complete': True} == done


class TestStore:
    def test_every_job_is_reachable_a_page_at_a_time(self, tmp_path: Path, keys: None) -> None:
        store = JobStore(tmp_path / 'console.db')
        spec = JobCreate(environments=['two_sum'], agent='anthropic-completion', model='m')
        ids = [store.create(spec, 'local').id for _ in range(30)]
        with make_client(tmp_path) as client:
            first = client.get('/api/jobs?limit=25').json()
            rest = client.get('/api/jobs?offset=25&limit=25').json()
            every = client.get('/api/jobs').json()

        assert first['total'] == rest['total'] == 30
        assert [job['id'] for job in first['jobs'] + rest['jobs']] == ids[::-1]
        assert len(every['jobs']) == 30

    def test_a_restart_fails_episodes_left_unfinished(self, tmp_path: Path, keys: None) -> None:
        store = JobStore(tmp_path / 'console.db')
        spec = JobCreate(environments=['two_sum'], agent='anthropic-completion', model='m')
        job = store.create(spec.model_copy(update={'repeats': 2}), 'local')
        store.claim(EpisodeKey(job.id, 'two_sum', 0))  # running when the UI stopped
        with make_client(tmp_path) as client:
            done = client.get(f'/api/jobs/{job.id}').json()

        assert done['status'] == 'completed' and done['no_verdict'] == 2
        was_running, was_queued = done['episodes']
        # What the running one's agent had used is not known, so the job's totals are not whole.
        assert was_running | NO_TOTALS == was_running and done['usage_complete'] is False
        # The queued one never started: it asked no model anything.
        assert was_queued | {**NO_TOTALS, 'steps': 0, 'usage_complete': True} == was_queued
        assert {e['error_type'] for e in done['episodes']} == {'interrupted'}
        assert {e['error'] for e in done['episodes']} == {
            'The DeepGym UI stopped before this episode finished.'
        }


class BlockingAgent:
    """Ends each episode with done once released, counting how many run at once."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.started = 0
        self.running = 0
        self.most_at_once = 0
        self.budgets: list[Budget] = []
        self._lock = threading.Lock()

    def run(
        self, session: Session, initial: Observation, *, task: str, budget: Budget
    ) -> AgentResult:
        with self._lock:
            self.started += 1
            self.running += 1
            self.most_at_once = max(self.most_at_once, self.running)
            self.budgets.append(budget)
        self.release.wait(30)
        session.step(Action(action_type='done'))
        with self._lock:
            self.running -= 1
        return AgentResult(trajectory=session.trajectory, termination_reason='completed')


def _cli_env(**settings: object) -> MultiTurnEnvironment:
    return MultiTurnEnvironment(
        task='finish',
        cli_provider_egress=True,
        allowed_actions=frozenset({'bash', 'done'}),
        final_verifier_code=PASSES,
        **settings,
    )


def _wait_until(condition, timeout_s: float = 30) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, 'condition never held'
        time.sleep(0.02)
