"""Tests for deepgym.traces: schema, provenance hashing, crash-safe capture, console storage."""

import base64
import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

import deepgym
from deepgym import ComputerUseEnvironment, DeepGym
from deepgym.adversarial import grading_fingerprint
from deepgym.console.episode_store import EpisodeStore, record_episode
from deepgym.exceptions import ActionError, DeepGymError, SandboxError, VerifierError
from deepgym.file_listing import LISTING_SCRIPT, ChangedFile, FileStat, parse_listing
from deepgym.models import Action, Environment, MultiTurnEnvironment, RunResult, Trajectory
from deepgym.sandboxes import SandboxImage
from deepgym.session import LOCAL_IMAGE, LocalBackend, Session
from deepgym.tools import REDACTED
from deepgym.traces import (
    AgentMeta,
    EnvFingerprint,
    Provenance,
    Trace,
    TracedSession,
    TraceMessage,
    TraceStep,
    TraceSummary,
    Usage,
    export_traces,
    load_trace,
    merge_copies,
    read_summary,
    rl_row,
    write_trace,
)
from deepgym.traces.capture import UNFINISHED
from deepgym.traces.checkout import deepgym_checkout, git_checkout
from deepgym.traces.schema import (
    NOT_RESOLVED,
    environment_sha256,
    json_text,
    sha256_text,
    sum_usage,
)
from tests.http_app import API_KEY, BIG, app_env
from tests.trace_samples import (
    ENV,
    TOO_DEEP,
    crashed_trace,
    graded_trace,
    imported_trace,
    unjudged_trace,
)

SRC = Path(__file__).resolve().parent.parent / 'src'

# Step verifier: half credit once out.txt exists, with details for the trace.
STEP_VERIFIER = (
    'import json, os, pathlib\n'
    'made = pathlib.Path("out.txt").exists()\n'
    'print(json.dumps({"score": 0.5 if made else 0.0, "passed": made,'
    ' "details": "step " + os.environ["STEP_NUMBER"]}))\n'
)
FINAL_VERIFIER = (
    'import json, pathlib\n'
    'ok = pathlib.Path("out.txt").read_text().strip() == "hello"\n'
    'print(json.dumps({"score": float(ok), "passed": ok, "details": "checked out.txt"}))\n'
)
WRITE_ENV = MultiTurnEnvironment(
    name='write_out',
    task='Write hello to out.txt',
    step_verifier_code=STEP_VERIFIER,
    final_verifier_code=FINAL_VERIFIER,
    max_steps=4,
)
# Final verifier: passes any reply and says which bytes it read, as their SHA-256.
REPLY_VERIFIER = (
    'import hashlib, json, os, pathlib\n'
    'reply = pathlib.Path(os.environ["DEEPGYM_FINAL_REPLY"]).read_bytes()\n'
    'print(json.dumps({"score": 1.0, "passed": True,'
    ' "details": hashlib.sha256(reply).hexdigest()}))\n'
)
ANSWER_ENV = MultiTurnEnvironment(
    name='answer', task='Who placed the largest order?', final_verifier_code=REPLY_VERIFIER
)
AGENT = AgentMeta(name='scripted', version='1', model='none', sampling={'temperature': 0.0})


@pytest.fixture(autouse=True)
def traces_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write traces into a temp directory."""
    directory = tmp_path / 'traces'
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(directory))
    return directory


@pytest.fixture(scope='module')
def dg() -> DeepGym:
    """Local DeepGym client."""
    return DeepGym(mode='local')


def _reply(content: str) -> list[TraceMessage]:
    return [TraceMessage(role='assistant', content=content)]


def _reject_constant(name: str) -> None:
    raise AssertionError(f'{name} is not valid JSON')


class _FailingScreenshots(LocalBackend):
    """A local backend with a 'desktop' whose screenshots fail after the first *ok*."""

    def __init__(self, ok: int) -> None:
        super().__init__()
        self.left = ok

    def start_desktop(self) -> None:
        """Pretend a desktop started."""

    def screenshot(self) -> str:
        """Return a screenshot while any are left, then fail."""
        self.left -= 1
        if self.left < 0:
            raise SandboxError('screenshot failed')
        return base64.b64encode(b'png').decode()


class _InterruptedScreenshots(_FailingScreenshots):
    """A 'desktop' interrupted (Ctrl-C) where _FailingScreenshots would fail."""

    def screenshot(self) -> str:
        try:
            return super().screenshot()
        except SandboxError:
            raise KeyboardInterrupt from None


class _ListedDesktop(_FailingScreenshots):
    """A 'desktop' that lists its own temp folder the way a sandbox lists its folders. Once
    *listings* of them are done, the next one fails with *failure*."""

    listings = 2
    failure: Exception = SandboxError('listing failed')

    def list_files(self) -> dict[str, FileStat]:
        """List the temp folder with LISTING_SCRIPT, or fail when no listing is left."""
        self.listings -= 1
        if self.listings < 0:
            raise self.failure
        done = subprocess.run(
            [sys.executable, '-I', '-c', LISTING_SCRIPT, str(self._dir)],
            capture_output=True,
            text=True,
            check=True,
        )
        return parse_listing(done.stdout)


# A desktop task with files from setup and no step verifier, which would add a file of its own.
SAVE_ENV = WRITE_ENV.model_copy(
    update={
        'step_verifier_code': '',
        'files': {'draft.txt': 'x', 'notes.txt': 'old', 'same.txt': 's'},
    }
)
# What an agent does to SAVE_ENV's files: one made, one grown to 8 bytes, one deleted.
SAVE = Action(
    action_type='bash', content='echo hello > out.txt && echo more >> notes.txt && rm draft.txt'
)
# The grade of an episode that takes SAVE (score, passed, error type), whether or not its
# files could be listed.
SAVED = (1.0, True, None)


def _desktop_trace(
    env: MultiTurnEnvironment,
    *,
    screenshots: int,
    path: Path,
    backend: type[_FailingScreenshots] = _FailingScreenshots,
) -> TracedSession:
    """Trace *env* as a desktop episode whose screenshots fail after *screenshots*."""
    env = env.model_copy(update={'desktop': True})
    provenance = Provenance(
        env=EnvFingerprint.of(env),
        agent=AGENT,
        provider='local',
        deepgym_version='test',
        started_at=datetime.now(timezone.utc),
    )
    return TracedSession(Session(env, backend(screenshots)), env, provenance, path)


class TestSchema:
    """The trace schema round-trips and rejects inconsistent data."""

    @pytest.mark.parametrize('make', [graded_trace, crashed_trace, unjudged_trace])
    def test_json_round_trip(self, make) -> None:
        trace = make()

        restored = Trace.model_validate_json(trace.model_dump_json())

        assert restored == trace

    def test_verdict_and_status(self) -> None:
        assert (graded_trace().status, graded_trace().has_verdict) == ('complete', True)
        assert (crashed_trace().status, crashed_trace().has_verdict) == ('incomplete', False)
        assert (unjudged_trace().status, unjudged_trace().has_verdict) == ('complete', False)

    def test_dump_carries_flags_and_exit_codes(self) -> None:
        data = graded_trace().model_dump(mode='json')

        assert (data['status'], data['has_verdict']) == ('complete', True)
        assert [step['exit_code'] for step in data['steps']] == [0, None, None]

    def test_models_are_frozen(self) -> None:
        with pytest.raises(ValidationError):
            graded_trace().task = 'other'  # type: ignore[misc]

    def test_token_ids_and_logprobs_must_align(self) -> None:
        with pytest.raises(ValidationError, match='same length'):
            TraceMessage(role='assistant', content='x', token_ids=(1, 2), logprobs=(-0.1,))

    def test_logprobs_must_be_finite(self) -> None:
        with pytest.raises(ValidationError):
            TraceMessage(role='assistant', content='x', logprobs=(float('nan'),))

    @pytest.mark.parametrize('reward', [float('inf'), float('nan'), -0.1, 1.5])
    def test_step_reward_must_be_a_score(self, reward: float) -> None:
        step = graded_trace().steps[0].model_dump()

        with pytest.raises(ValidationError):
            TraceStep.model_validate({**step, 'reward': reward})

    @pytest.mark.parametrize('trace_id', ['../escape', 'a/b', '', 'x' * 65])
    def test_trace_id_is_path_safe(self, trace_id: str) -> None:
        with pytest.raises(ValidationError):
            Trace.model_validate({**graded_trace().model_dump(), 'trace_id': trace_id})

    def test_unknown_schema_version_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Trace.model_validate({**graded_trace().model_dump(), 'schema_version': '2.0'})

    @pytest.mark.parametrize('version', ['1.0', '1.1', '1.2'])
    def test_a_trace_from_before_the_final_reply_loads_without_one(self, version: str) -> None:
        older = graded_trace().model_dump(exclude={'final_reply'})

        trace = Trace.model_validate({**older, 'schema_version': version})

        assert trace.final_reply is None

    @pytest.mark.parametrize('version', ['1.0', '1.1', '1.2', '1.3'])
    def test_a_trace_from_before_unattached_messages_loads_without_any(self, version: str) -> None:
        older = graded_trace().model_dump(exclude={'unattached_messages'})

        trace = Trace.model_validate({**older, 'schema_version': version})

        assert trace.unattached_messages == ()

    def test_a_message_names_the_weight_version_that_wrote_it(self, tmp_path: Path) -> None:
        reply = TraceMessage(role='assistant', content='done', weight_version='step-1200')
        trace = graded_trace().model_copy(update={'unattached_messages': (reply,)})

        assert load_trace(write_trace(trace, tmp_path / 'versioned.jsonl')) == trace
        with pytest.raises(ValidationError):
            TraceMessage(role='assistant', content='done', weight_version='')

    def test_a_trace_from_before_weight_versions_loads_without_any(self) -> None:
        older = graded_trace().model_dump()
        for step in older['steps']:
            for message in step['messages']:
                del message['weight_version']

        trace = Trace.model_validate({**older, 'schema_version': '1.5'})

        assert trace == graded_trace().model_copy(update={'schema_version': '1.5'})

    @pytest.mark.parametrize('version', ['1.0', '1.1', '1.2', '1.3', '1.4', '1.5', '1.6'])
    def test_a_trace_from_before_changed_files_loads_without_them(self, version: str) -> None:
        older = graded_trace().model_dump(exclude={'files_changed', 'files_unlisted'})

        trace = Trace.model_validate({**older, 'schema_version': version})

        assert (trace.files_changed, trace.files_unlisted) == (None, None)

    def test_non_finite_case_timing_survives_a_round_trip(self) -> None:
        result = RunResult.model_validate_json(
            graded_trace().result.model_dump_json()[:-1]
            + ', "cases": [{"passed": true, "execution_time_ms": 1e999}]}'
        )
        trace = graded_trace().model_copy(update={'result': result})

        restored = Trace.model_validate_json(json_text(trace))

        assert restored.result.cases[0].execution_time_ms == 0.0
        assert restored == trace

    def test_naive_timestamps_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Trace.model_validate(
                {**graded_trace().model_dump(), 'finished_at': datetime(2026, 1, 1)}
            )

    def test_steps_must_be_in_order(self) -> None:
        trace = graded_trace()

        with pytest.raises(ValidationError, match='step indexes'):
            trace.model_validate({**trace.model_dump(), 'steps': trace.model_dump()['steps'][::-1]})

    def test_usage_totals_sum_the_steps_and_unattached_usage(self) -> None:
        graded = graded_trace()

        assert graded.usage == Usage(
            input_tokens=1330,
            output_tokens=59,
            cache_read_tokens=7250,
            cache_write_tokens=300,
            reasoning_tokens=17,
        )
        assert graded.cost_usd == pytest.approx(0.007)
        dumped = graded.model_dump(mode='json')
        assert (dumped['usage'], dumped['cost_usd']) == (graded.usage.model_dump(), 0.007)
        # Unknown is never 0: nothing reported usage.
        assert (crashed_trace().usage, crashed_trace().cost_usd) == (None, None)

    def test_unattached_usage_alone_is_the_total(self) -> None:
        usage = Usage(input_tokens=5, output_tokens=1)
        trace = crashed_trace().model_copy(
            update={'unattached_usage': usage, 'unattached_cost_usd': 0.5}
        )

        assert (trace.usage, trace.cost_usd) == (usage, 0.5)

    @pytest.mark.parametrize('unpriced', ['step', 'unattached'])
    def test_total_cost_is_unknown_when_any_usage_has_no_cost(self, unpriced: str) -> None:
        trace = graded_trace()
        if unpriced == 'step':
            step = trace.steps[1].model_copy(update={'cost_usd': None})
            trace = trace.model_copy(update={'steps': (trace.steps[0], step, trace.steps[2])})
        else:
            trace = trace.model_copy(update={'unattached_cost_usd': None})

        assert trace.usage == graded_trace().usage
        assert trace.cost_usd is None

    def test_unattached_cost_needs_usage(self) -> None:
        with pytest.raises(ValidationError, match='unattached_cost_usd needs the usage'):
            Trace.model_validate({**graded_trace().model_dump(), 'unattached_usage': None})

    def test_reasoning_is_unknown_when_any_part_is(self) -> None:
        assert (Usage(reasoning_tokens=2) + Usage(reasoning_tokens=3)).reasoning_tokens == 5
        assert (Usage(reasoning_tokens=5) + Usage()).reasoning_tokens is None
        assert (Usage() + Usage(reasoning_tokens=5)).reasoning_tokens is None
        parts = [(Usage(input_tokens=1, reasoning_tokens=1), None), (None, None)]
        assert sum_usage(parts) == (Usage(input_tokens=1, reasoning_tokens=1), None)

    def test_incomplete_usage_is_a_lower_bound_with_an_unknown_cost(self) -> None:
        trace = graded_trace().model_copy(update={'usage_complete': False})

        assert trace.usage == graded_trace().usage
        assert trace.cost_usd is None
        assert trace.model_dump(mode='json')['usage_complete'] is False

    @pytest.mark.parametrize('cost', [float('nan'), float('inf'), -0.01])
    def test_step_cost_must_be_a_finite_amount(self, cost: float) -> None:
        step = graded_trace().steps[0].model_dump()

        with pytest.raises(ValidationError):
            TraceStep.model_validate({**step, 'cost_usd': cost})

    def test_step_cost_needs_usage(self) -> None:
        step = graded_trace().steps[0].model_dump()

        with pytest.raises(ValidationError, match='cost_usd needs the usage'):
            TraceStep.model_validate({**step, 'usage': None})

    def test_to_trajectory_skips_rejected_steps(self) -> None:
        trace = graded_trace()

        trajectory = trace.to_trajectory()

        assert [action.action_type for _, action in trajectory.steps] == ['bash', 'done']
        assert trajectory.steps[0][0] == trace.initial_observation
        assert trajectory.final_observation == trace.steps[2].observation
        assert trajectory.step_rewards == [0.5, 0.5]

    def test_merge_copies_keeps_the_furthest_and_refuses_disagreement(self) -> None:
        graded = graded_trace()
        unfinished = {'finished_at': None}
        unstarted = graded.model_copy(
            update={'initial_observation': None, 'steps': (), 'result': None, **unfinished}
        )
        snapshot = graded.model_copy(update={'result': None, **unfinished})
        crashed = snapshot.model_copy(update={'error': UNFINISHED})
        failed = graded.result.model_copy(update={'score': 0.0, 'passed': False})
        regraded = graded.model_copy(update={'prior_results': (graded.result,), 'result': failed})

        # A traced episode takes no action once graded, nor a grade once finished, and it
        # never clears an error, though a later one may replace it.
        graded_early = graded.model_copy(update={'steps': graded.steps[:1], **unfinished})
        erred = snapshot.model_copy(update={'error': 'VerifierError: invalid final output'})
        erred_again = graded.model_copy(update={'error': 'VerifierError: timed out'})

        assert merge_copies([unstarted, graded, snapshot]) == [graded]
        assert merge_copies([snapshot, crashed]) == [crashed]
        assert merge_copies([crashed, erred]) == [erred]  # a real error over a guessed crash
        assert merge_copies([graded.model_copy(update=unfinished), regraded]) == [regraded]
        assert merge_copies([erred, erred_again]) == [erred_again]
        for copies in (
            [graded, regraded],
            [graded, graded_early],
            [graded, graded.model_copy(update={'task': 'other'})],
            [erred, graded],
            [erred, erred.model_copy(update={'error': 'VerifierError: timed out'})],
            # Graded after the error, then crashed: the log's copy can't show the error.
            [erred, graded.model_copy(update={**unfinished, 'error': UNFINISHED})],
        ):
            with pytest.raises(ValueError, match='trace0001'):
                merge_copies(copies)

    def test_merge_copies_keeps_a_lone_copy_without_ranking_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        graded = graded_trace()
        old = graded.model_copy(update={'schema_version': '1.0'})
        erred = graded.model_copy(
            update={'result': None, 'finished_at': None, 'error': 'VerifierError: timed out'}
        )
        lone = [
            trace.model_copy(update={'trace_id': f'lone{number}'})
            for number, trace in enumerate((graded, old, erred))
        ]
        ranked = []
        monkeypatch.setattr(
            'deepgym.traces.copies._progress', lambda trace: ranked.append(trace) or (0,)
        )

        assert (merge_copies(lone), ranked) == (lone, [])

    def test_merge_copies_names_the_traces_whose_copies_disagree(self) -> None:
        first = graded_trace()
        second = first.model_copy(update={'trace_id': 'trace0002'})
        third = first.model_copy(update={'trace_id': 'trace0003'})
        changed = {'task': 'other'}

        with pytest.raises(ValueError) as one:
            merge_copies([first, second, second.model_copy(update=changed)])
        with pytest.raises(ValueError) as two:
            merge_copies(
                [third, third.model_copy(update=changed), first, first.model_copy(update=changed)]
            )

        # Text a page shows as it is: the ids by name, in the order given.
        assert str(one.value) == 'Copies of trace trace0002 disagree; keep the right copy'
        assert str(two.value) == (
            'Copies of traces trace0003, trace0001 disagree; keep the right copy of each'
        )

    def test_merge_copies_fills_a_1_0_console_copy_from_its_event_log(self) -> None:
        # Schema 1.0 logged every grade but kept only the last in memory, so in the console.
        graded = graded_trace().model_copy(update={'schema_version': '1.0'})
        failed = graded.result.model_copy(update={'score': 0.0, 'passed': False})
        logged = graded.model_copy(update={'prior_results': (failed,)})
        snapshot = graded.model_copy(update={'result': failed, 'finished_at': None})
        other = graded.result.model_copy(update={'score': 0.5})

        assert merge_copies([graded, logged]) == [logged]
        assert merge_copies([snapshot, logged]) == [logged]
        with pytest.raises(ValueError, match='trace0001'):
            merge_copies([graded.model_copy(update={'result': other}), logged])

    def test_merge_copies_never_drops_the_messages_no_step_followed(self) -> None:
        # They are recorded after the last step: of two copies as far along, the one holding
        # more of them is the later one, whichever comes first.
        graded = graded_trace()
        snapshot = graded.model_copy(update={'result': None, 'finished_at': None})
        said = snapshot.model_copy(update={'unattached_messages': tuple(_reply('All written.'))})
        both = (*said.unattached_messages, *_reply('Thanks.'))
        finished = graded.model_copy(update={'unattached_messages': both})

        assert merge_copies([snapshot, said]) == merge_copies([said, snapshot]) == [said]
        assert merge_copies([said, finished]) == [finished]
        for other in (
            snapshot.model_copy(update={'unattached_messages': tuple(_reply('Nothing to do.'))}),
            graded,  # finished without the message the earlier copy holds
        ):
            with pytest.raises(ValueError, match='trace0001'):
                merge_copies([said, other])

    def test_only_schema_1_1_continues_a_turn_without_messages(self) -> None:
        trace = graded_trace()
        bare = trace.steps[1].model_copy(update={'messages': ()})
        current = trace.model_copy(update={'steps': (trace.steps[0], bare, trace.steps[2])})
        # In schema 1.0 a step without messages had none recorded: it joins no turn.
        legacy = current.model_copy(update={'schema_version': '1.0'})

        assert current.turns == [[1, 2], [3]]
        assert legacy.turns == [[1], [2], [3]]
        assert rl_row(current) is not None and rl_row(legacy) is None

    def test_to_trajectory_adds_rewards_as_the_session_does(self) -> None:
        first, _, last = graded_trace().steps
        steps = (
            first.model_copy(update={'reward': 0.1}),
            first.model_copy(update={'index': 2, 'reward': 0.2}),
            last.model_copy(update={'reward': 0.3}),
        )

        trajectory = graded_trace().model_copy(update={'steps': steps}).to_trajectory()

        # A running total, as Session keeps; sum() gives 0.6 here from Python 3.12 on.
        assert trajectory.total_reward == 0.1 + 0.2 + 0.3

    def test_to_trajectory_never_moves_a_reward_to_another_step(self) -> None:
        trace = graded_trace()
        # An older trace: the first step's verifier gave no verdict and the episode went on.
        unjudged = trace.steps[0].model_copy(update={'reward': None})
        trace = trace.model_copy(update={'steps': (unjudged, *trace.steps[1:])})

        assert trace.to_trajectory().step_rewards == []

    def test_to_trajectory_keeps_the_rewards_of_a_trace_imported_without_a_fingerprint(
        self,
    ) -> None:
        imported = imported_trace()

        assert imported.provenance.env.step_verifier_sha256 is None and imported.step_verified
        assert imported.to_trajectory() == graded_trace().to_trajectory()
        assert imported.to_trajectory().step_rewards == [0.5, 0.5]


class TestProvenance:
    """Content hashes are stable and track what defines the environment."""

    def test_fingerprint_fields(self) -> None:
        fingerprint = EnvFingerprint.of(ENV, variant=2, seed=7, reference='ref')

        assert (fingerprint.name, fingerprint.variant, fingerprint.seed) == ('write_notes', 2, 7)
        assert fingerprint.image_digest == 'sha256:' + 'ab' * 32
        assert fingerprint.reference_sha256 is not None
        assert fingerprint.step_verifier_sha256 is not None

    def test_environment_hash_is_pinned(self) -> None:
        # Changing this hash invalidates every recorded trace's fingerprint: don't, lightly.
        assert environment_sha256(ENV) == (
            '7f142979bcdf5748ac3baa872a5db2a58d701da9bb29b7451d747e8a3777b6f9'
        )

    def test_file_verifier_counts_by_its_source_not_its_path(self, tmp_path: Path) -> None:
        def env_in(folder: Path, verifier: str) -> Environment:
            folder.mkdir()
            (folder / 'verifier.py').write_text(verifier)
            return Environment(name='e', task='t', verifier_path=folder / 'verifier.py')

        here = env_in(tmp_path / 'checkout', 'return 1.0\n')
        moved = env_in(tmp_path / 'site-packages', 'return 1.0\n')
        edited = env_in(tmp_path / 'edited', 'return 0.0\n')

        assert environment_sha256(here) == environment_sha256(moved)
        assert environment_sha256(here) != environment_sha256(edited)
        assert grading_fingerprint(here) != grading_fingerprint(edited)

    def test_hash_ignores_string_hash_seed(self) -> None:
        code = (
            'from deepgym import ComputerUseEnvironment\n'
            'from deepgym.traces.schema import environment_sha256\n'
            "files = {'b': '2', 'a': '1'}\n"
            "env = ComputerUseEnvironment(task='t', final_verifier_code='v', files=files)\n"
            'print(environment_sha256(env))\n'
        )
        hashes = {
            subprocess.run(
                [sys.executable, '-c', code],
                capture_output=True,
                text=True,
                check=True,
                env={**os.environ, 'PYTHONHASHSEED': seed, 'PYTHONPATH': str(SRC)},
            ).stdout.strip()
            for seed in ('0', '1', '2')
        }

        expected = ComputerUseEnvironment(
            task='t', final_verifier_code='v', files={'a': '1', 'b': '2'}
        )
        assert hashes == {environment_sha256(expected)}

    def test_hash_tracks_content_not_spelling(self) -> None:
        base = environment_sha256(ENV)

        assert environment_sha256(ENV.model_copy(update={'max_steps': None})) == base
        assert environment_sha256(ENV.model_copy(update={'setup_script': 'true'})) != base
        assert environment_sha256(ENV.model_copy(update={'final_verifier_code': 'x'})) != base

    def test_single_turn_fingerprint_tracks_verifier_content_not_its_path(
        self, tmp_path: Path
    ) -> None:
        verifier = tmp_path / 'verifier.py'
        verifier.write_text('print(1.0)\n')
        moved = tmp_path / 'moved.py'
        moved.write_text('print(1.0)\n')
        on_disk = Environment(task='t', verifier_path=verifier)

        fingerprint = EnvFingerprint.of(on_disk)

        assert fingerprint.verifier_sha256 == sha256_text('print(1.0)\n')
        assert fingerprint.step_verifier_sha256 is None
        assert environment_sha256(Environment(task='t', verifier_path=moved)) == (
            fingerprint.environment_sha256
        )
        verifier.write_text('print(0.0)\n')
        assert environment_sha256(on_disk) != fingerprint.environment_sha256

    def test_subclass_defaults_change_the_hash(self) -> None:
        shell = MultiTurnEnvironment(task='t')
        desktop = ComputerUseEnvironment(task='t')

        assert environment_sha256(shell) != environment_sha256(desktop)

    def test_trace_records_code_and_image_identity(self, dg: DeepGym, tmp_path: Path) -> None:
        pq = pytest.importorskip('pyarrow.parquet')
        with dg.trace(WRITE_ENV, AGENT) as tr:
            tr.start()
        trace = load_trace(tr.path)
        export_traces([trace], 'jsonl', tmp_path / 'traces.jsonl')
        export_traces([trace], 'parquet', tmp_path / 'traces.parquet')
        export_traces([trace], 'atif', tmp_path / 'atif')

        provenance = trace.provenance
        head = subprocess.run(['git', '-C', str(SRC), 'rev-parse', 'HEAD'], capture_output=True)
        assert trace.schema_version == '1.7'
        assert provenance.deepgym_version == deepgym.__version__
        assert provenance.deepgym_commit == (head.stdout.decode().strip() or None)
        assert (provenance.deepgym_commit, provenance.deepgym_dirty) == deepgym_checkout()
        assert (provenance.env.image, provenance.env.image_digest) == (None, None)
        assert provenance.env.digest_unavailable == LOCAL_IMAGE.unavailable
        (jsonl,) = [
            json.loads(line) for line in (tmp_path / 'traces.jsonl').read_text().splitlines()
        ]
        (parquet,) = pq.read_table(tmp_path / 'traces.parquet').to_pylist()
        atif = json.loads((tmp_path / 'atif' / f'{trace.trace_id}.json').read_text())
        for exported in (jsonl, json.loads(parquet['trace']), atif['extra']['deepgym']):
            assert exported['schema_version'] == '1.7'
            assert Provenance.model_validate(exported['provenance']) == provenance

    def test_git_checkout(self, tmp_path: Path) -> None:
        package = tmp_path / 'repo' / 'pkg'
        package.mkdir(parents=True)
        (package / '__init__.py').write_text('x = 1\n')

        def git(*args: str) -> str:
            config = (
                'user.name=t', 'user.email=t@t', 'commit.gpgsign=false', 'core.hooksPath=/dev/null'
            )  # fmt: skip
            options = [part for setting in config for part in ('-c', setting)]
            command = ['git', '-C', str(package), *options, *args]
            return subprocess.run(command, check=True, capture_output=True, text=True).stdout

        assert git_checkout(package) == (None, None)  # not in a repository
        git('init', '--quiet')
        assert git_checkout(package) == (None, None)  # untracked: some other project's checkout
        git('add', '.')
        git('commit', '--quiet', '-m', 'first')
        head = git('rev-parse', 'HEAD').strip()
        assert git_checkout(package) == (head, False)
        # Rewritten after it was loaded: git sees no change, but the loaded code may differ.
        loaded = (package / '__init__.py').stat().st_mtime
        assert git_checkout(package, since=loaded) == (head, False)
        os.utime(package / '__init__.py', (loaded + 5, loaded + 5))
        assert git_checkout(package, since=loaded) == (head, True)
        (package / 'new.py').write_text('y = 2\n')
        assert git_checkout(package) == (head, True)
        git('config', 'status.showUntrackedFiles', 'no')  # must not hide the new module
        assert git_checkout(package) == (head, True)
        (package / 'new.py').unlink()
        (package / '__init__.py').write_text('x = 2\n')
        assert git_checkout(package) == (head, True)

    def test_booted_image_takes_only_the_providers_digest(self) -> None:
        pinned = 'python:3.12-slim@sha256:' + 'cd' * 32
        env = WRITE_ENV.model_copy(update={'image': pinned})

        unbooted = EnvFingerprint.of(env.model_copy(update={'image': 'python:3.12-slim'}))
        resolved = unbooted.booted(
            SandboxImage('docker.io/library/python:3.12-slim', 'sha256:ab', None)
        )
        # Built on top of the pinned image: the pin doesn't identify what booted.
        built = EnvFingerprint.of(env).booted(SandboxImage(pinned, None, 'built, no digest'))

        assert (unbooted.image_digest, unbooted.digest_unavailable) == (None, NOT_RESOLVED)
        assert EnvFingerprint.of(env).image_digest == 'sha256:' + 'cd' * 32
        assert (resolved.image, resolved.image_digest, resolved.digest_unavailable) == (
            'docker.io/library/python:3.12-slim', 'sha256:ab', None
        )  # fmt: skip
        assert (built.image, built.image_digest, built.digest_unavailable) == (
            pinned, None, 'built, no digest'
        )  # fmt: skip


class TestCapture:
    """dg.trace records as the episode runs and keeps partial traces."""

    def test_local_episode_end_to_end(self, dg: DeepGym, traces_dir: Path) -> None:
        with dg.trace(WRITE_ENV, AGENT, variant=0, seed=3) as tr:
            obs = tr.start()
            prompt = [TraceMessage(role='user', content=f'{WRITE_ENV.task}\n{obs.content}')]
            tr.step(Action(action_type='bash', content='echo hello > out.txt'), [
                *prompt,
                TraceMessage(role='assistant', content='echo', token_ids=(5,), logprobs=(-0.5,)),
            ])  # fmt: skip
            tr.step(Action(action_type='done'), _reply('done'))
            result = tr.score()

        trace = load_trace(tr.path)
        assert trace == tr.trace
        assert tr.path.parent == traces_dir
        assert result.passed and trace.has_verdict and trace.error is None
        assert trace.provenance.provider == 'local'
        assert trace.provenance.env.seed == 3
        assert trace.provenance.env.verifier_sha256 == EnvFingerprint.of(WRITE_ENV).verifier_sha256
        assert [step.reward for step in trace.steps] == [0.5, 0.5]
        assert trace.steps[0].step_verifier == {
            'score': 0.5,
            'passed': True,
            'details': 'step 1',
            'exit_code': 0,
        }
        assert trace.steps[0].exit_code == 0
        assert trace.steps[0].messages[-1].token_ids == (5,)
        assert trace.steps[1].observation is not None and trace.steps[1].observation.done

    def test_usage_is_recorded_with_its_step(self, dg: DeepGym) -> None:
        usage = Usage(input_tokens=90, output_tokens=12, cache_read_tokens=400)

        with dg.trace(WRITE_ENV, AGENT) as tr:
            tr.start()
            tr.step(Action(action_type='bash', content='echo hello > out.txt'), usage=usage)
            tr.step(Action(action_type='done'), usage=usage, cost_usd=0.25)
            tr.score()

        trace = load_trace(tr.path)
        assert trace == tr.trace
        assert [(step.usage, step.cost_usd) for step in trace.steps] == [
            (usage, None),
            (usage, 0.25),
        ]
        assert trace.usage == usage + usage
        assert trace.cost_usd is None  # the first step's cost is unknown

    def test_unattached_usage_is_recorded_outside_any_step(self, dg: DeepGym) -> None:
        closing = Usage(input_tokens=300, output_tokens=20, cache_read_tokens=900)

        with dg.trace(WRITE_ENV, AGENT) as tr:
            tr.start()
            tr.step(Action(action_type='bash', content='echo hello > out.txt'), usage=closing)
            tr.record_unattached_usage(closing, 0.01)
            tr.record_unattached_usage(closing, 0.02)  # calls add up
            with pytest.raises(ValidationError):
                tr.record_unattached_usage(closing, -1.0)  # refused before it is written
            tr.score()

        trace = load_trace(tr.path)
        assert trace == tr.trace
        assert trace.steps[0].usage == closing
        assert (trace.unattached_usage, trace.unattached_cost_usd) == (
            closing + closing,
            pytest.approx(0.03),
        )
        assert trace.usage == closing + closing + closing
        assert trace.cost_usd is None  # the step's usage has no cost
        with pytest.raises(DeepGymError, match='closed'):
            tr.record_unattached_usage(closing)

    def test_messages_no_step_followed_are_recorded_in_order(self, dg: DeepGym) -> None:
        turn = _reply('echo hello > out.txt')
        observed = TraceMessage(role='tool', content='ok')
        closing = TraceMessage(
            role='assistant', content='Written.', token_ids=(7, 8), logprobs=(-0.1, -0.2)
        )

        with dg.trace(WRITE_ENV, AGENT) as tr:
            tr.start()
            tr.step(Action(action_type='bash', content='echo hello > out.txt'), turn)
            tr.record_unattached_messages([observed])
            tr.record_unattached_messages([])  # nothing to keep: no record is written
            tr.record_unattached_messages([closing])  # calls add up, in order
            tr.score()

        trace = load_trace(tr.path)
        assert trace == tr.trace
        assert trace.steps[0].messages == tuple(turn)
        assert trace.unattached_messages == (observed, closing)
        assert tr.path.read_text().count('"event":"messages"') == 2
        assert read_summary(tr.path) == TraceSummary.of(trace)
        with pytest.raises(DeepGymError, match='closed'):
            tr.record_unattached_messages([closing])

    def test_incomplete_usage_is_recorded(self, dg: DeepGym) -> None:
        with dg.trace(WRITE_ENV, AGENT) as tr:
            tr.start()
            tr.record_unattached_usage(Usage(input_tokens=7), 0.5)
            tr.mark_usage_incomplete()

        trace = load_trace(tr.path)
        assert trace == tr.trace
        assert (trace.usage_complete, trace.usage, trace.cost_usd) == (
            False,
            Usage(input_tokens=7),
            None,
        )

    @pytest.mark.parametrize(
        'event',
        [
            {'event': 'usage', 'usage': {'input_tokens': 1}},  # no cost_usd key
            {'event': 'usage', 'cost_usd': 0.1},  # no usage key
            {'event': 'usage', 'usage': {'input_tokens': 1}, 'cost_usd': 'x'},
            {'event': 'usage', 'usage': {'input_tokens': 1}, 'cost_usd': -1},
            {'event': 'usage', 'usage': {'input_tokens': 1}, 'cost_usd': float('nan')},
            {'event': 'usage', 'usage': {'input_tokens': 1}, 'cost_usd': float('inf')},
            {'event': 'usage', 'usage': {'input_tokens': -1}, 'cost_usd': None},
            {'event': 'usage', 'usage': 5, 'cost_usd': None},
        ],
    )
    def test_a_malformed_usage_event_is_a_validation_error(self, dg: DeepGym, event: dict) -> None:
        with dg.trace(WRITE_ENV, AGENT) as tr:
            tr.start()
        with tr.path.open('a') as file:
            file.write(json.dumps(event) + '\n')  # NaN and Infinity as Python writes them

        with pytest.raises(ValidationError):
            load_trace(tr.path)

    def test_a_step_that_cannot_be_recorded_is_refused_before_acting(self, dg: DeepGym) -> None:
        with dg.trace(WRITE_ENV, AGENT) as tr:
            tr.start()
            with pytest.raises(ValidationError, match='cost_usd needs the usage'):
                tr.step(Action(action_type='bash', content='echo hello > out.txt'), cost_usd=0.1)

            assert tr.trajectory.steps == [] and tr.trace.steps == ()
            tr.step(Action(action_type='bash', content='echo hello > out.txt'))
            assert [step.index for step in tr.trace.steps] == [1]

    def test_no_step_verifier_means_no_step_reward(self, dg: DeepGym) -> None:
        env = WRITE_ENV.model_copy(update={'step_verifier_code': ''})

        with dg.trace(env, AGENT) as tr:
            tr.start()
            tr.step(Action(action_type='done'))

        step = load_trace(tr.path).steps[0]
        assert (step.reward, step.step_verifier) == (None, None)

    def test_exception_keeps_partial_trace(self, dg: DeepGym) -> None:
        with pytest.raises(RuntimeError, match='policy crashed'):
            with dg.trace(WRITE_ENV, AGENT) as tr:
                tr.start()
                tr.step(Action(action_type='bash', content='echo hello > out.txt'))
                raise RuntimeError('policy crashed')

        trace = load_trace(tr.path)
        assert trace.status == 'incomplete' and not trace.has_verdict
        assert trace.error == 'RuntimeError: policy crashed'
        assert len(trace.steps) == 1 and trace.finished_at is not None

    def test_a_failed_delete_on_exit_keeps_the_result_and_any_body_error(
        self, dg: DeepGym, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        def failing_delete(tr: object) -> None:
            backend = tr._session._backend
            real_close = backend.close

            def close() -> None:
                real_close()
                raise SandboxError('Could not delete sandbox local-session')

            monkeypatch.setattr(backend, 'close', close)

        with dg.trace(WRITE_ENV, AGENT) as tr:
            failing_delete(tr)
            tr.start()
            tr.step(Action(action_type='bash', content='echo hello > out.txt'))
            tr.step(Action(action_type='done'))
            result = tr.score()
        with pytest.raises(RuntimeError, match='policy crashed'), dg.trace(WRITE_ENV, AGENT) as tr:
            failing_delete(tr)
            tr.start()
            raise RuntimeError('policy crashed')

        assert result.passed
        assert 'Could not delete sandbox local-session' in caplog.text

    def test_a_failed_delete_is_retried_by_the_next_close(
        self, dg: DeepGym, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tr = dg.trace(WRITE_ENV, AGENT)
        backend = tr._session._backend
        real_close = backend.close
        deletes: list[str] = []

        def flaky_close() -> None:
            deletes.append('attempt')
            if len(deletes) == 1:
                raise SandboxError('Could not delete sandbox local-session')
            real_close()

        monkeypatch.setattr(backend, 'close', flaky_close)
        tr.start()
        with pytest.raises(SandboxError, match='Could not delete'):
            tr.close()
        tr.close()
        tr.close()

        assert len(deletes) == 2
        events = [json.loads(line)['event'] for line in tr.path.read_text().splitlines()]
        assert events.count('end') == 1 and load_trace(tr.path).finished_at is not None

    def test_rejected_action_is_recorded(self, dg: DeepGym) -> None:
        env = WRITE_ENV.model_copy(update={'allowed_actions': frozenset({'bash', 'done'})})

        with dg.trace(env, AGENT) as tr:
            tr.start()
            with pytest.raises(ActionError):
                tr.step(Action(action_type='code', content='print(1)'), _reply('print(1)'))
            tr.step(Action(action_type='done'), _reply('done'))

        trace = load_trace(tr.path)
        rejected, done = trace.steps
        assert rejected.observation is None and rejected.error.startswith('ActionError')
        assert (rejected.index, done.index) == (1, 2)
        assert done.error is None and trace.error is None  # the episode went on

    def test_failing_step_verifier_is_recorded(self, dg: DeepGym) -> None:
        env = WRITE_ENV.model_copy(update={'step_verifier_code': 'print("not a score")'})

        with pytest.raises(VerifierError), dg.trace(env, AGENT) as tr:
            tr.start()
            tr.step(Action(action_type='bash', content='echo hi'))

        trace = load_trace(tr.path)
        step = trace.steps[0]
        assert step.error.startswith('VerifierError') and step.reward is None
        assert step.observation is not None and step.observation.done
        assert trace.error.startswith('VerifierError') and trace.status == 'incomplete'

    def test_failing_final_verifier_is_recorded(self, dg: DeepGym) -> None:
        env = WRITE_ENV.model_copy(update={'final_verifier_code': 'print("garbage")'})

        with dg.trace(env, AGENT) as tr:
            tr.start()
            tr.step(Action(action_type='done'))
            with pytest.raises(VerifierError):
                tr.score()

        trace = load_trace(tr.path)
        assert trace.result is None and trace.error.startswith('VerifierError')

    @pytest.mark.parametrize(
        'reply',
        ['', 'Schmidt', '{"a":1,  "response": {"headers": 5}, "a": 2}', BIG + ' é', 'a\ud800b'],
        ids=['none', 'text', 'json', 'long', 'lone_surrogate'],
    )
    def test_the_final_reply_is_recorded_as_the_verifier_read_it(
        self, dg: DeepGym, reply: str
    ) -> None:
        """Whole, and never read as JSON; what UTF-8 can't hold is the '?' it is in the file."""
        recorded = reply.replace('\ud800', '?')

        with dg.trace(ANSWER_ENV, AGENT) as tr:
            tr.start()
            unscored = tr.trace.final_reply
            tr.reply(reply)
            result = tr.score()

        trace = load_trace(tr.path)
        assert trace == tr.trace
        assert (unscored, trace.final_reply) == (None, recorded)
        assert result.output == sha256_text(recorded)  # the bytes the verifier read
        assert read_summary(tr.path) == TraceSummary.of(trace)

    def test_tool_credentials_are_redacted_from_the_recorded_final_reply(self, dg: DeepGym) -> None:
        """As in a tool's result; the verifier still reads the reply as the agent gave it."""
        reply = f'{{"key":  "{API_KEY}"}}'
        env = app_env('http://127.0.0.1', final_verifier_code=REPLY_VERIFIER)

        with dg.trace(env, AGENT) as tr:
            tr.start()
            tr.reply(reply)
            result = tr.score()

        assert result.output == sha256_text(reply)
        assert load_trace(tr.path).final_reply == f'{{"key":  "{REDACTED}"}}'
        assert API_KEY not in tr.path.read_text()

    def test_the_final_reply_is_recorded_before_a_grade_that_raises(self, dg: DeepGym) -> None:
        """Given as a done action's content here, which the session takes through step()."""
        env = WRITE_ENV.model_copy(update={'final_verifier_code': 'print("garbage")'})

        with dg.trace(env, AGENT) as tr:
            tr.start()
            tr.step(Action(action_type='done', content='Schmidt'))
            with pytest.raises(VerifierError):
                tr.score()

        trace = load_trace(tr.path)
        assert trace == tr.trace
        assert (trace.result, trace.final_reply) == (None, 'Schmidt')

    def test_no_final_verifier_is_no_verdict(self, dg: DeepGym) -> None:
        env = WRITE_ENV.model_copy(update={'final_verifier_code': ''})

        with dg.trace(env, AGENT) as tr:
            tr.start()
            tr.step(Action(action_type='done'))
            tr.score()

        trace = load_trace(tr.path)
        assert trace.status == 'complete' and not trace.has_verdict
        assert trace.result.error_type == 'no_verifier'

    def test_no_actions_after_scoring(self, dg: DeepGym) -> None:
        with dg.trace(WRITE_ENV, AGENT) as tr:
            tr.start()
            tr.step(Action(action_type='bash', content='echo hello > out.txt'))
            tr.score()
            with pytest.raises(DeepGymError, match='already scored'):
                tr.step(Action(action_type='bash', content='rm out.txt'))

        trace = load_trace(tr.path)
        assert len(trace.steps) == 1 and trace.has_verdict

    def test_every_grade_is_kept(self, dg: DeepGym, tmp_path: Path) -> None:
        # A flaky final verifier: fails the first time it grades, passes after.
        flaky = (
            'import json, pathlib\n'
            'again = pathlib.Path("graded").exists()\n'
            'pathlib.Path("graded").write_text("x")\n'
            'print(json.dumps({"score": float(again), "passed": again}))\n'
        )
        env = WRITE_ENV.model_copy(update={'final_verifier_code': flaky})

        with dg.trace(env, AGENT) as tr:
            tr.start()
            tr.step(Action(action_type='done'))
            first, second = tr.score(), tr.score()
        export_traces([load_trace(tr.path)], 'jsonl', tmp_path / 'out.jsonl')

        trace = load_trace(tr.path)
        assert (first.passed, second.passed) == (False, True)
        assert (trace.prior_results, trace.result) == ((first,), second)
        assert trace == tr.trace
        (row,) = [json.loads(line) for line in (tmp_path / 'out.jsonl').read_text().splitlines()]
        assert Trace.model_validate(row) == trace

    def test_nan_verifier_output_stays_strict_json(self, dg: DeepGym, tmp_path: Path) -> None:
        env = WRITE_ENV.model_copy(
            update={'step_verifier_code': 'print(\'{"score": 0.5, "metrics": {"x": NaN}}\')'}
        )

        with dg.trace(env, AGENT) as tr:
            tr.start()
            tr.step(Action(action_type='bash', content='echo hello > out.txt'))
        export_traces([load_trace(tr.path)], 'jsonl', tmp_path / 'out.jsonl')

        for path in (tr.path, tmp_path / 'out.jsonl'):
            for line in path.read_text().splitlines():
                json.loads(line, parse_constant=_reject_constant)
        verifier = load_trace(tr.path).steps[0].step_verifier
        assert verifier == {'score': 0.5, 'metrics': {'x': None}, 'exit_code': 0}

    def test_killed_process_leaves_an_incomplete_trace(self, traces_dir: Path) -> None:
        code = (
            'import os\n'
            'from deepgym import DeepGym\n'
            'from deepgym.models import Action, MultiTurnEnvironment\n'
            'from deepgym.traces import AgentMeta\n'
            "env = MultiTurnEnvironment(task='t', final_verifier_code='print(1)')\n"
            "tr = DeepGym(mode='local').trace(env, AgentMeta(name='a'))\n"
            'tr.start()\n'
            "tr.step(Action(action_type='bash', content='echo one'))\n"
            'os._exit(9)\n'
        )

        proc = subprocess.run(
            [sys.executable, '-c', code],
            env={**os.environ, 'PYTHONPATH': str(SRC)},
            capture_output=True,
            text=True,
        )

        assert proc.returncode == 9, proc.stderr
        (path,) = traces_dir.glob('*.jsonl')
        trace = load_trace(path)
        assert trace.status == 'incomplete' and trace.error == UNFINISHED
        assert trace.steps[0].observation.content.strip() == 'one'

    def test_record_cut_mid_write_is_dropped(self, dg: DeepGym) -> None:
        with dg.trace(WRITE_ENV, AGENT) as tr:
            tr.start()
            tr.step(Action(action_type='bash', content='echo hello > out.txt'))
        lines = tr.path.read_text().splitlines()
        tr.path.write_text('\n'.join(lines[:3]) + '\n' + lines[3][:20])

        trace = load_trace(tr.path)

        assert len(trace.steps) == 1 and trace.error == UNFINISHED

    def test_record_cut_inside_a_character_is_dropped(self, dg: DeepGym) -> None:
        with dg.trace(WRITE_ENV, AGENT) as tr:
            tr.start()
        cut = '{"event": "step", "note": "é"'.encode()[:-2]  # ends mid UTF-8 sequence
        tr.path.write_bytes(tr.path.read_bytes() + cut)

        assert load_trace(tr.path).trace_id == tr.trace_id

    def test_trace_keeps_its_own_copies(self, dg: DeepGym) -> None:
        action = Action(action_type='bash', content='echo hello > out.txt')
        with dg.trace(WRITE_ENV, AGENT) as tr:
            tr.start()
            observation = tr.step(action).observation
            result = tr.score()
            action.content = 'rm -rf /'
            observation.content = 'forged'
            result.score = 0.25
            tr.trace.steps[0].observation.content = 'forged too'

        assert tr.trace == load_trace(tr.path)
        assert tr.trace.steps[0].action.content == 'echo hello > out.txt'
        assert tr.trace.result.score == 1.0

    def test_environment_is_snapshotted(self, dg: DeepGym) -> None:
        env = WRITE_ENV.model_copy(deep=True)
        tr = dg.trace(env, AGENT)
        env.final_verifier_code = 'print(1.0)'
        env.task = 'changed'

        with tr:
            tr.start()
            tr.step(Action(action_type='bash', content='echo nope > out.txt'))
            result = tr.score()

        assert result.score == 0.0  # the fingerprinted verifier ran, not the edited one
        assert load_trace(tr.path).task == WRITE_ENV.task == tr.trace.task

    def test_concurrent_steps_run_one_at_a_time(self, dg: DeepGym) -> None:
        env = WRITE_ENV.model_copy(update={'step_verifier_code': '', 'max_steps': 10})
        with dg.trace(env, AGENT) as tr:
            tr.start()
            with ThreadPoolExecutor(4) as pool:
                list(
                    pool.map(
                        lambda n: tr.step(Action(action_type='bash', content=f'echo {n}')), range(4)
                    )
                )

        assert [step.index for step in load_trace(tr.path).steps] == [1, 2, 3, 4]

    def test_step_verifier_error_is_not_a_reward(self, dg: DeepGym, tmp_path: Path) -> None:
        broken = (
            'print(\'{"score": 0, "passed": false, "error_type": "sandbox_error"}\')\n'
            'raise SystemExit(2)\n'
        )
        env = WRITE_ENV.model_copy(update={'step_verifier_code': broken})

        with dg.trace(env, AGENT) as tr:
            tr.start()
            with pytest.raises(VerifierError, match='no verdict'):
                tr.step(Action(action_type='bash', content='echo hello > out.txt'), _reply('echo'))
            tr.score()
        export_traces([load_trace(tr.path)], 'jsonl', tmp_path / 'rl.jsonl', rows='rl')

        trace = load_trace(tr.path)
        assert trace.steps[0].reward is None and trace.steps[0].error.startswith('VerifierError')
        assert not trace.has_verdict and trace.result.error_type == 'verifier_error'
        assert json.loads((tmp_path / 'rl.jsonl').read_text())['step_rewards'] == [None]

    def test_failed_screenshot_ends_the_episode_without_a_replay(self, tmp_path: Path) -> None:
        tr = _desktop_trace(WRITE_ENV, screenshots=1, path=tmp_path / 't.jsonl')
        action = Action(action_type='bash', content='echo hello > out.txt')

        with tr:
            first = tr.start()
            with pytest.raises(SandboxError, match='screenshot failed'):
                tr.step(action)
            # A retry would apply the action again and score it twice.
            with pytest.raises(DeepGymError, match='not running'):
                tr.step(action)
            result = tr.score()

        trajectory = tr._session.trajectory
        assert trajectory.steps == [(first, action)]
        assert (trajectory.step_rewards, trajectory.final_observation) == ([], None)
        # No provider failure behind it, so it follows from the agent's actions: a 0.
        assert (result.has_verdict, result.error_type) == (True, 'policy_sandbox_failure')
        trace = load_trace(tr.path)
        (step,) = trace.steps
        assert step.applied and step.observation is None
        assert (step.reward, step.step_verifier) == (None, None)
        assert step.error == 'SandboxError: screenshot failed'
        assert trace.error == step.error  # what ended the episode, a bash step
        assert trace.to_trajectory() == trajectory  # replay keeps the action it can't show

    def test_an_interrupted_step_stays_in_the_trace(self, tmp_path: Path) -> None:
        tr = _desktop_trace(
            WRITE_ENV, screenshots=1, path=tmp_path / 't.jsonl', backend=_InterruptedScreenshots
        )

        with pytest.raises(KeyboardInterrupt), tr:
            tr.start()
            tr.step(Action(action_type='bash', content='echo hello > out.txt'))

        (step,) = load_trace(tr.path).steps
        assert step.applied and step.error == 'KeyboardInterrupt: '
        assert len(tr._session.trajectory.steps) == 1

    def test_replay_keeps_an_action_whose_screenshot_failed(self, tmp_path: Path) -> None:
        tr = _desktop_trace(WRITE_ENV, screenshots=1, path=tmp_path / 't.jsonl')
        with tr:
            tr.start()
            with pytest.raises(SandboxError, match='screenshot failed'):
                tr.step(Action(action_type='bash', content='echo hello > out.txt'))

        trajectory = load_trace(tr.path).to_trajectory()

        assert trajectory == tr._session.trajectory
        assert (len(trajectory.steps), trajectory.step_rewards) == (1, [])  # never graded

    def test_failed_step_verifier_never_reuses_an_earlier_verdict(self, tmp_path: Path) -> None:
        verifier = 'import os\nprint(0.5 if os.environ["STEP_NUMBER"] == "1" else "garbage")\n'
        env = WRITE_ENV.model_copy(update={'step_verifier_code': verifier})
        tr = _desktop_trace(env, screenshots=3, path=tmp_path / 't.jsonl')

        with tr:
            tr.start()
            tr.step(Action(action_type='bash', content='echo one'))
            with pytest.raises(VerifierError):
                tr.step(Action(action_type='bash', content='echo two'))

        first, second = load_trace(tr.path).steps
        assert first.reward == 0.5
        assert (second.reward, second.step_verifier) == (None, None)
        assert second.observation.screenshot is not None and second.observation.done

    def test_a_desktop_episode_records_the_files_it_changed(self, tmp_path: Path) -> None:
        tr = _desktop_trace(
            SAVE_ENV, screenshots=3, path=tmp_path / 't.jsonl', backend=_ListedDesktop
        )
        backend = tr._session._backend

        with tr:
            tr.start()
            tr.step(SAVE)
            result = tr.score()
            tr.score()  # a later grade compares nothing again

        assert (result.score, result.passed, result.error_type) == SAVED
        trace = load_trace(tr.path)
        assert trace == tr.trace
        assert trace.files_changed == (
            ChangedFile(path=str(backend._dir / 'draft.txt'), change='deleted', size_bytes=None),
            ChangedFile(path=str(backend._dir / 'notes.txt'), change='changed', size_bytes=8),
            ChangedFile(path=str(backend._dir / 'out.txt'), change='created', size_bytes=6),
        )
        assert (trace.files_unlisted, backend.listings) == (None, 0)
        assert read_summary(tr.path) == TraceSummary.of(trace)

    def test_a_desktop_episode_that_changed_no_file_records_none(self, tmp_path: Path) -> None:
        tr = _desktop_trace(
            SAVE_ENV, screenshots=3, path=tmp_path / 't.jsonl', backend=_ListedDesktop
        )

        with tr:
            tr.start()
            tr.step(Action(action_type='bash', content='cat notes.txt'))
            tr.score()

        trace = load_trace(tr.path)
        assert trace == tr.trace
        assert (trace.files_changed, trace.files_unlisted) == ((), None)

    @pytest.mark.parametrize('listings', [0, 1], ids=['at_the_start', 'at_scoring'])
    @pytest.mark.parametrize(
        'failure',
        [SandboxError('listing failed'), ConnectionError('reset')],
        ids=['sandbox_error', 'provider_error'],
    )
    def test_a_listing_that_fails_never_fails_the_episode(
        self, tmp_path: Path, listings: int, failure: Exception
    ) -> None:
        tr = _desktop_trace(
            SAVE_ENV, screenshots=3, path=tmp_path / 't.jsonl', backend=_ListedDesktop
        )
        backend = tr._session._backend
        backend.listings, backend.failure = listings, failure

        with tr:
            tr.start()
            tr.step(SAVE)
            result = tr.score()

        assert (result.score, result.passed, result.error_type) == SAVED
        trace = load_trace(tr.path)
        assert trace == tr.trace
        assert (trace.files_changed, trace.error) == (None, None)
        assert trace.files_unlisted == f'{type(failure).__name__}: {failure}'
        assert backend.listings == -1  # one failure, and no listing after it
        assert read_summary(tr.path) == TraceSummary.of(trace)

    def test_a_desktop_episode_never_scored_compares_no_files(self, tmp_path: Path) -> None:
        tr = _desktop_trace(
            SAVE_ENV, screenshots=3, path=tmp_path / 't.jsonl', backend=_ListedDesktop
        )

        with tr:
            tr.start()
            tr.step(SAVE)

        trace = load_trace(tr.path)
        assert (trace.files_changed, trace.files_unlisted) == (None, None)
        assert tr._session._backend.listings == 1

    def test_an_episode_without_a_desktop_lists_no_files(self, dg: DeepGym) -> None:
        with dg.trace(WRITE_ENV, AGENT) as tr:
            tr.start()
            tr.step(Action(action_type='bash', content='echo hello > out.txt'))
            tr.score()

        trace = load_trace(tr.path)
        assert trace == tr.trace
        assert (trace.files_changed, trace.files_unlisted) == (None, None)

    def test_replay_gives_a_failed_step_no_reward(self, dg: DeepGym) -> None:
        verifier = 'import os\nprint(0.5 if os.environ["STEP_NUMBER"] == "1" else "garbage")\n'
        env = WRITE_ENV.model_copy(update={'step_verifier_code': verifier})

        with dg.trace(env, AGENT) as tr:
            tr.start()
            tr.step(Action(action_type='bash', content='echo one'))
            with pytest.raises(VerifierError):
                tr.step(Action(action_type='bash', content='echo two'))

        trajectory = load_trace(tr.path).to_trajectory()
        assert (len(trajectory.steps), trajectory.step_rewards) == (2, [0.5])

    def test_replay_without_a_step_verifier_counts_zero(self, dg: DeepGym) -> None:
        env = WRITE_ENV.model_copy(update={'step_verifier_code': ''})

        with dg.trace(env, AGENT) as tr:
            tr.start()
            tr.step(Action(action_type='bash', content='echo one'))

        assert load_trace(tr.path).to_trajectory().step_rewards == [0.0]

    @pytest.mark.parametrize(
        ('verifier', 'verified'),
        [(STEP_VERIFIER, True), ('', False)],
        ids=['step-verifier', 'none'],
    )
    def test_a_trajectory_says_whether_a_step_verifier_graded_it(
        self, dg: DeepGym, verifier: str, verified: bool
    ) -> None:
        env = WRITE_ENV.model_copy(update={'step_verifier_code': verifier})

        with dg.trace(env, AGENT) as tr:
            tr.start()
            tr.step(Action(action_type='bash', content='echo one'))

        assert tr.trajectory.step_verified is verified
        assert load_trace(tr.path).to_trajectory().step_verified is verified

    def test_malformed_step_verifier_error_type_keeps_the_step(self, dg: DeepGym) -> None:
        verifier = 'print(\'{"score": 0.5, "error_type": []}\')\n'
        env = WRITE_ENV.model_copy(update={'step_verifier_code': verifier})

        with dg.trace(env, AGENT) as tr:
            tr.start()
            with pytest.raises(VerifierError, match='no verdict'):
                tr.step(Action(action_type='bash', content='echo one'))

        (step,) = load_trace(tr.path).steps
        assert step.reward is None and step.error.startswith('VerifierError')

    def test_closed_trace_refuses_everything(self, dg: DeepGym) -> None:
        tr = dg.trace(WRITE_ENV, AGENT)
        tr.start()
        tr.close()

        for call in (tr.start, tr.score, lambda: tr.step(Action(action_type='done'))):
            with pytest.raises(DeepGymError, match='closed'):
                call()
        assert load_trace(tr.path).steps == ()

    def test_steps_outside_the_episode_are_refused(self, dg: DeepGym) -> None:
        with dg.trace(WRITE_ENV, AGENT) as tr:
            with pytest.raises(DeepGymError, match='not running'):
                tr.step(Action(action_type='done'))
            with pytest.raises(DeepGymError, match='never started'):
                tr.score()
            tr.start()
            tr.step(Action(action_type='done'))
            with pytest.raises(DeepGymError, match='not running'):
                tr.step(Action(action_type='done'))

        assert len(load_trace(tr.path).steps) == 1

    @pytest.mark.parametrize(
        ('record', 'reason'),
        [('{broken', 'Expecting property name'), (TOO_DEEP, 'nested too deep to read')],
        ids=['broken', 'too deep'],
    )
    def test_corrupt_record_raises(self, dg: DeepGym, record: str, reason: str) -> None:
        with dg.trace(WRITE_ENV, AGENT) as tr:
            tr.start()
        lines = tr.path.read_text().splitlines()
        tr.path.write_text('\n'.join([lines[0], record, *lines[1:]]) + '\n')

        with pytest.raises(DeepGymError, match=f'corrupt trace record: {reason}'):
            load_trace(tr.path)

    def test_not_a_trace_file(self, tmp_path: Path) -> None:
        path = tmp_path / 'rows.jsonl'
        path.write_text('{"event": "step"}\n')

        with pytest.raises(DeepGymError, match='not a deepgym trace'):
            load_trace(path)

    @pytest.mark.parametrize('make', [graded_trace, crashed_trace, unjudged_trace])
    def test_written_trace_loads_back_unchanged(self, make, tmp_path: Path) -> None:
        trace = make()
        path = write_trace(trace, tmp_path / 'trace.jsonl')

        restored = load_trace(path)

        assert restored == trace
        with pytest.raises(FileExistsError):
            write_trace(trace, path)

    def test_traces_never_overwrite(self, dg: DeepGym, tmp_path: Path) -> None:
        first = dg.trace(WRITE_ENV, AGENT)
        first.path = tmp_path / 'same.jsonl'
        first.path.write_text('taken\n')

        with pytest.raises(FileExistsError):
            first.start()
        first.close()

        assert first.path.read_text() == 'taken\n'


class TestReadSummary:
    """read_summary agrees with load_trace without parsing the steps."""

    def test_scored_trace(self, dg: DeepGym) -> None:
        with dg.trace(WRITE_ENV, AGENT) as tr:
            tr.start()
            tr.step(Action(action_type='bash', content='echo hello > out.txt'))
            tr.step(Action(action_type='done'))
            tr.score()

        summary = read_summary(tr.path)

        assert summary == TraceSummary.of(load_trace(tr.path))
        assert summary.steps == 2 and summary.has_verdict and summary.result.passed

    def test_unscored_and_cut_traces(self, dg: DeepGym) -> None:
        with pytest.raises(RuntimeError), dg.trace(WRITE_ENV, AGENT) as crashed:
            crashed.start()
            crashed.step(Action(action_type='bash', content='echo hello > out.txt'))
            raise RuntimeError('policy crashed')
        with dg.trace(WRITE_ENV, AGENT) as cut:
            cut.start()
            cut.step(Action(action_type='bash', content='echo hello > out.txt'))
        lines = cut.path.read_text().splitlines()
        cut.path.write_text('\n'.join(lines[:3]) + '\n' + lines[3][:20])

        for path in (crashed.path, cut.path):
            summary = read_summary(path)
            assert summary == TraceSummary.of(load_trace(path))
            assert summary.result is None and not summary.has_verdict
        assert read_summary(cut.path).error == UNFINISHED

    def test_grades_and_the_first_observation_are_counted(
        self, dg: DeepGym, tmp_path: Path
    ) -> None:
        with dg.trace(WRITE_ENV, AGENT) as tr:
            tr.start()
            tr.step(Action(action_type='bash', content='echo hello > out.txt'))
            tr.score()
            tr.score()
        never_started = write_trace(
            crashed_trace().model_copy(update={'initial_observation': None, 'steps': ()}),
            tmp_path / 'never-started.jsonl',
        )

        regraded, unstarted = read_summary(tr.path), read_summary(never_started)

        assert (regraded.regrades, regraded.started) == (1, True)
        assert (unstarted.regrades, unstarted.started, unstarted.result) == (0, False, None)
        for path, summary in ((tr.path, regraded), (never_started, unstarted)):
            trace = load_trace(path)
            assert summary == TraceSummary.of(trace)

    def test_a_summary_has_no_earlier_grades_without_a_last_one(self) -> None:
        summary = TraceSummary.of(crashed_trace()).model_dump()

        with pytest.raises(ValidationError, match='regrades need a final result'):
            TraceSummary.model_validate({**summary, 'regrades': 1})

    def test_desktop_trace_with_screenshots(self, tmp_path: Path) -> None:
        tr = _desktop_trace(WRITE_ENV, screenshots=3, path=tmp_path / 't.jsonl')
        with tr:
            tr.start()
            tr.step(Action(action_type='bash', content='echo hello > out.txt'))
            tr.score()

        assert read_summary(tr.path) == TraceSummary.of(load_trace(tr.path))

    def test_written_trace_with_unattached_and_incomplete_usage(self, tmp_path: Path) -> None:
        trace = graded_trace().model_copy(update={'usage_complete': False})
        path = write_trace(trace, tmp_path / 'usage.jsonl')

        assert load_trace(path) == trace
        assert read_summary(path) == TraceSummary.of(trace)

    def test_written_trace_with_a_final_reply(self, tmp_path: Path) -> None:
        trace = graded_trace().model_copy(update={'final_reply': 'Schmidt'})
        path = write_trace(trace, tmp_path / 'reply.jsonl')

        assert load_trace(path) == trace
        assert read_summary(path) == TraceSummary.of(trace)

    def test_written_trace_with_messages_no_step_followed(self, tmp_path: Path) -> None:
        closing = (TraceMessage(role='assistant', content='I will not.'),)
        trace = graded_trace().model_copy(update={'unattached_messages': closing})
        path = write_trace(trace, tmp_path / 'closing.jsonl')

        assert load_trace(path) == trace
        assert read_summary(path) == TraceSummary.of(trace)

    @pytest.mark.parametrize(
        'files',
        [
            {'files_changed': (ChangedFile(path='/h/a.xlsx', change='created', size_bytes=9),)},
            {'files_changed': ()},
            {'files_unlisted': 'SandboxError: listing failed'},
        ],
        ids=['changed', 'none_changed', 'unlisted'],
    )
    def test_written_trace_with_what_is_known_of_changed_files(
        self, files: dict[str, object], tmp_path: Path
    ) -> None:
        trace = graded_trace().model_copy(update=files)
        path = write_trace(trace, tmp_path / 'files.jsonl')

        assert load_trace(path) == trace
        assert read_summary(path) == TraceSummary.of(trace)

    def test_not_a_trace(self, tmp_path: Path) -> None:
        export = tmp_path / 'export.jsonl'
        export.write_text('{"trace_id": "t1"}\n')

        with pytest.raises(DeepGymError, match='not a deepgym trace file'):
            read_summary(export)


class TestConsoleStorage:
    """record_episode stores traces next to the replay frames, backward compatibly."""

    def test_record_trace_keeps_replay_and_trace(self, tmp_path: Path) -> None:
        db = tmp_path / 'console.db'
        trace = graded_trace()

        episode_id = record_episode(trace, db_path=db)

        store = EpisodeStore(db)
        detail = store.get(episode_id)
        assert detail is not None and detail.environment == 'write_notes'
        assert [frame.content for frame in detail.frames] == ['$ ', '', '']
        assert detail.result == trace.result
        assert store.screenshot(episode_id, 0) is not None
        assert store.traces() == ([trace], 0)

    def test_trajectory_still_records(self, tmp_path: Path) -> None:
        db = tmp_path / 'console.db'

        record_episode(Trajectory(), environment='legacy', db_path=db)

        assert EpisodeStore(db).traces() == ([], 1)

    def test_trace_with_separate_result_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match='carries its own result'):
            record_episode(graded_trace(), graded_trace().result, db_path=tmp_path / 'c.db')

    def test_old_database_gains_trace_column(self, tmp_path: Path) -> None:
        db = tmp_path / 'console.db'
        with sqlite3.connect(db) as conn:
            conn.execute(
                'CREATE TABLE episodes (id TEXT PRIMARY KEY, environment TEXT NOT NULL, '
                'steps INTEGER NOT NULL, total_reward REAL NOT NULL, score REAL, passed INTEGER, '
                'frames TEXT NOT NULL, result TEXT, created_at TEXT NOT NULL)'
            )
            conn.execute(
                "INSERT INTO episodes VALUES ('old', 'e', 0, 0, NULL, NULL, '[]', NULL, 't')"
            )
        conn.close()

        record_episode(graded_trace(), db_path=db)

        store = EpisodeStore(db)
        assert store.traces() == ([graded_trace()], 1)
        assert store.get('old') is not None


def test_exported_local_episode_is_trainable(dg: DeepGym, tmp_path: Path) -> None:
    """A real local episode goes from capture to an RL row with its rewards."""
    with dg.trace(WRITE_ENV, AGENT) as tr:
        tr.start()
        prompt = TraceMessage(role='user', content=WRITE_ENV.task)
        command = 'echo hello > out.txt'
        obs = tr.step(Action(action_type='bash', content=command), [prompt, *_reply(command)])[0]
        seen = TraceMessage(role='user', content=f'exit {obs.metadata["exit_code"]}')
        tr.step(Action(action_type='done'), [seen, *_reply('done')])
        tr.score()

    report = export_traces([load_trace(tr.path)], 'jsonl', tmp_path / 'rl.jsonl', rows='rl')

    (row,) = [json.loads(line) for line in (tmp_path / 'rl.jsonl').read_text().splitlines()]
    assert report.written == 1
    assert (row['reward'], row['passed'], row['step_rewards']) == (1.0, True, [0.5, 0.5])
    assert [(m['role'], m['content']) for m in row['messages']] == [
        ('user', WRITE_ENV.task),
        ('assistant', command),
        ('user', 'exit 0'),
        ('assistant', 'done'),
    ]
