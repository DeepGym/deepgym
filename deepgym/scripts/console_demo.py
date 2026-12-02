"""Fill a folder with real local runs, so the DeepGym UI opens on honest data.

    python scripts/console_demo.py --out ~/.deepgym/demo
    python scripts/console_demo.py --out ~/.deepgym/demo --trace run.jsonl 'Fill a ramp'

The QA gate runs for real on every built-in gym (``run_qa``, as ``deepgym qa`` does) and its
report goes in ``qa/``. A gym the gate cannot judge on this machine is skipped, and the reason
printed. The gate keeps no runs, so for every other gym its control answers (the reference, an
empty file and the gate's stub, the "shortcut") are scored once more through the runner the UI
starts runs with: each is a run in ``console.db`` and a graded trace in ``traces/``. One drill
gym whose verifier stalls gives a run with no verdict. Computer use needs a sandbox, so one
scripted episode on a pretend desktop stands in for it, labelled "demo fixture". ``--trace``
replays an episode that was recorded for real in its place: the event log is copied as it is.
Nothing here calls a model, Docker or the network.
"""

import argparse
import base64
import importlib.resources
import json
import shlex
import shutil
import struct
import sys
import time
import zlib
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from deepgym.console import record_episode
from deepgym.console.run_store import RunStore
from deepgym.console.runner import Runner
from deepgym.console.schemas import RunDetail, RunSpec, RunSummary, TaskSetCreate
from deepgym.console.taskset_store import TaskSetStore
from deepgym.models import Action, Environment, MultiTurnEnvironment, Observation
from deepgym.qa import QAReport, run_qa
from deepgym.qa.checks import stub_solution
from deepgym.qa.report import write_atomically
from deepgym.registry import entry_label, load_environment
from deepgym.session import LocalBackend, Session
from deepgym.traces import (
    TRACE_READ_ERRORS,
    AgentMeta,
    Provenance,
    Trace,
    TracedSession,
    TraceStep,
    load_trace,
    write_trace,
)
from deepgym.traces.schema import environment_sha256

DRILL = 'infrastructure-failure drill'
FIXTURE = 'demo fixture: scripted desktop'
FIXTURE_AGENT = 'scripted demo actions'
PORT = 8080
"""The port ``deepgym console`` serves on by default."""

_POLL_S = 0.05

_DRILL_GYM = Environment(
    name=DRILL,
    task=(
        'Drill, not a real task. The verifier of this gym stalls before it reads the answer, '
        'so the run outlasts its 1 second limit and DeepGym gives it no verdict: an '
        'infrastructure failure is never a score of 0 and never a fail.'
    ),
    verifier_code=(
        'import time\n\n\n'
        'def verify(solution_path, test_cases_path=None):\n'
        '    time.sleep(60)  # the induced fault: stall before reading the answer\n'
        '    return 1.0\n'
    ),
    timeout=1,
)
_DRILL_ANSWER = '# Any answer: the verifier stalls before it reads this file.\n'

_STEP_VERIFIER = """\
import json
import pathlib

saved = pathlib.Path('notes/out.txt').exists()
details = 'notes/out.txt exists' if saved else 'notes/out.txt not saved yet'
print(json.dumps({'score': float(saved), 'passed': saved, 'details': details}))
"""
_FINAL_VERIFIER = """\
import json
import pathlib

path = pathlib.Path('notes/out.txt')
right = path.exists() and path.read_text().strip() == 'hello'
details = 'notes/out.txt holds hello' if right else 'notes/out.txt does not hold hello'
print(json.dumps({'score': float(right), 'passed': right, 'details': details}))
"""
_FIXTURE_GYM = MultiTurnEnvironment(
    name=FIXTURE,
    task=(
        'Demo fixture, not a real run: computer use needs a sandbox with a desktop, and the '
        'demo seed runs without one. The clicks and keys of this scripted episode go nowhere '
        'and every screenshot is a blank placeholder; the shell step and both verifiers are '
        'real. Task: save the word hello to notes/out.txt.'
    ),
    step_verifier_code=_STEP_VERIFIER,
    final_verifier_code=_FINAL_VERIFIER,
    desktop=True,
    allowed_actions=frozenset({'click', 'type', 'key', 'bash', 'done'}),
)
_FIXTURE_ACTIONS = (
    Action(action_type='click', x=420, y=120),
    Action(action_type='type', content='hello'),
    Action(action_type='key', content='ctrl+s'),
    Action(action_type='bash', content='mkdir -p notes && echo hello > notes/out.txt'),
    Action(action_type='done'),
)


def _flat_png(width: int, height: int, gray: int) -> bytes:
    """Encode a grayscale PNG of one colour."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body))

    header = struct.pack('>IIBBBBB', width, height, 8, 0, 0, 0, 0)
    rows = (b'\x00' + bytes([gray]) * width) * height
    image = chunk(b'IHDR', header) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b'')
    return b'\x89PNG\r\n\x1a\n' + image


_BLANK_SCREEN = base64.b64encode(_flat_png(640, 400, 0x99)).decode()


class _PretendDesktop(LocalBackend):
    """A local session with a pretend desktop: GUI actions do nothing, and every screenshot
    is the same blank placeholder."""

    def start_desktop(self) -> None:
        """Pretend a desktop started."""

    def act(self, action: Action) -> None:
        """Pretend the GUI action happened."""

    def screenshot(self) -> str:
        """Return the blank placeholder as a base64 PNG."""
        return _BLANK_SCREEN


def builtin_gyms() -> list[str]:
    """Return the registry ids of the gyms that ship with DeepGym, in registry order.

    ``list_environments()`` also lists the benchmarks imported on this machine, so this
    reads the package's own registry.
    """
    registry = importlib.resources.files('deepgym') / 'envs' / 'registry.json'
    entries = json.loads(registry.read_text(encoding='utf-8'))['environments']
    return [entry_label(entry) for entry in entries]


def _write_report(report: QAReport, qa_dir: Path) -> Path:
    """Write *report* in *qa_dir*, named and formatted as ``deepgym qa`` writes it
    (``write_report`` takes its folder from ``$DEEPGYM_QA_DIR`` only), and return its path."""
    path = qa_dir / f'{report.environment.replace("/", "_")}.json'
    write_atomically(path, report.model_dump_json(indent=2) + '\n')
    return path


def _trace(env: Environment, provenance: Provenance, run: RunDetail) -> Trace:
    """Return the trace of one finished run: the answer as its only action, then its grade.

    A run that raised has no grade, so its step is not applied and carries the error, and
    the trace has no result: it reads as no verdict.
    """
    graded = run.result is not None
    step = TraceStep(
        index=1,
        action=Action(action_type='code', content=run.solution),
        observation=Observation(content='', step=1, done=True) if graded else None,
        applied=graded,
        error=run.error,
        timestamp=datetime.fromisoformat(run.created_at),
        duration_ms=run.duration_ms,
    )
    return Trace(
        trace_id=uuid4().hex,
        task=env.task,
        provenance=provenance,
        initial_observation=Observation(content='', step=0),
        steps=(step,),
        result=run.result,
        error=run.error,
        finished_at=datetime.fromisoformat(run.finished_at),
    )


def _outcome(run: RunDetail) -> str:
    """Say how *run* came out: its score and verdict, or why it has no verdict."""
    if run.passed is None:
        return f'no verdict ({run.error_type})'
    return f'{run.score:.2f} {"pass" if run.passed else "fail"}'


class _Recorder:
    """Record one seeding in a folder: runs in its database, traces in its traces folder."""

    def __init__(self, out: Path) -> None:
        self.db = out / 'console.db'
        self.traces = out / 'traces'
        self.runs = RunStore(self.db)
        # The custom answers run here are this script's own: an empty file and a stub.
        self.runner = Runner(self.runs, allow_local_exec=True)
        self.dg = self.runner.client('local')

    def controls(self, label: str, env: Environment, answers: Mapping[str, str]) -> list[RunDetail]:
        """Score each control answer through the runner the UI starts runs with, then write
        each run's trace in the traces folder.

        Args:
            label: The name the runs are listed under.
            env: The gym.
            answers: Each control's name and its answer; 'reference' is the gym's reference.

        Returns:
            The finished runs, in the order of *answers*.
        """
        provenance = self.dg.provenance(
            env, AgentMeta(name='QA control'), reference=answers.get('reference')
        )
        fingerprint = environment_sha256(env)
        specs = [
            RunSpec(
                environment=label,
                solution=answer,
                reference=control == 'reference',
                environment_sha256=fingerprint,
            )
            for control, answer in answers.items()
        ]
        runs = self._finished(self.runner.submit(self.dg, 'local', [(spec, env) for spec in specs]))
        for control, run in zip(answers, runs):
            agent = AgentMeta(name=f'QA control: {control}')
            trace = _trace(env, provenance.model_copy(update={'agent': agent}), run)
            write_trace(trace, self.traces / f'{trace.trace_id}.jsonl')
        return runs

    def fixture(self) -> Trace:
        """Play the scripted demo-fixture episode on a pretend desktop, tracing it as
        ``dg.trace`` would, and record it as an episode the UI can replay."""
        session = Session(_FIXTURE_GYM, _PretendDesktop())
        provenance = self.dg.provenance(_FIXTURE_GYM, AgentMeta(name=FIXTURE_AGENT))
        booted = provenance.env.booted(session.booted_image())
        traced = TracedSession(
            session,
            _FIXTURE_GYM,
            provenance.model_copy(update={'env': booted}),
            self.traces / f'demo-fixture-{uuid4().hex}.jsonl',
        )
        with traced:
            traced.start()
            for action in _FIXTURE_ACTIONS:
                traced.step(action)
            traced.score()
        record_episode(traced.trace, db_path=self.db)
        return traced.trace

    def episode(self, log: Path, name: str, trace: Trace) -> None:
        """Copy the event log of an episode recorded elsewhere into the traces folder, as it
        is, and record it as an episode the UI can replay.

        Args:
            log: A file written by ``dg.trace``.
            name: The name the episode is listed under; empty keeps the gym name in the log.
            trace: The trace the log holds.

        Raises:
            FileExistsError: If the traces folder holds a file of that name; a trace never
                overwrites another.
        """
        self.traces.mkdir(parents=True, exist_ok=True)
        with log.open('rb') as source, (self.traces / log.name).open('xb') as copy:
            shutil.copyfileobj(source, copy)
        record_episode(trace, environment=name, db_path=self.db)

    def _finished(self, queued: Sequence[RunSummary]) -> list[RunDetail]:
        """Wait for the runner's background pool, then return each run as the database has it."""
        while True:
            runs = [run for item in queued if (run := self.runs.get(item.id))]
            if all(run.finished_at for run in runs):
                return runs
            time.sleep(_POLL_S)


def load_recorded(logs: Sequence[tuple[Path, str]], out: Path) -> list[tuple[Path, str, Trace]]:
    """Load the event log of each episode recorded for real, before anything runs.

    The gyms take minutes, and a log that cannot be replayed would fail only after them.

    Args:
        logs: Each event log (a file written by ``dg.trace``) with the name to list its
            episode under; empty keeps the gym name in the log.
        out: The folder to seed: each log is copied into its ``traces/`` under its own name.

    Returns:
        Each log and its name with the trace the log holds, as :func:`seed` takes them.

    Raises:
        ValueError: If a log cannot be read as a trace, or its copy would take the name of
            another log's or of a file already in ``traces/``: a trace never overwrites
            another.
    """
    recorded: list[tuple[Path, str, Trace]] = []
    for log, name in logs:
        try:
            trace = load_trace(log)
        except TRACE_READ_ERRORS as exc:
            why = f'{type(exc).__name__}: {exc}'
            raise ValueError(f'{log} could not be read as a trace: {why}') from exc
        copy = out / 'traces' / log.name
        if copy.exists():
            raise ValueError(f'{log} would be copied over {copy}: a trace never overwrites another')
        if twin := next((other for other, _, _ in recorded if other.name == log.name), None):
            raise ValueError(f'{log} and {twin} would both be copied to {copy}: rename one')
        recorded.append((log, name, trace))
    return recorded


def seed(
    out: Path,
    gyms: Sequence[str] | None = None,
    recorded: Sequence[tuple[Path, str, Trace]] = (),
) -> Iterator[str]:
    """Seed *out* with real local runs, one gym at a time.

    Args:
        out: Folder that gets ``console.db``, ``qa/`` and ``traces/``.
        gyms: Registry ids of the gyms to run; None runs every built-in gym.
        recorded: Episodes recorded for real, as :func:`load_recorded` returns them. They
            take the fixture's place.

    Yields:
        One summary line per gym, the drill and each recorded episode (the fixture without
        any) as each finishes, then the totals.
    """
    qa_dir = out / 'qa'
    qa_dir.mkdir(parents=True, exist_ok=True)
    recorder = _Recorder(out)
    names = builtin_gyms() if gyms is None else gyms
    ran: list[str] = []
    try:
        for name in names:
            report = run_qa(name, recorder.dg)
            path = _write_report(report, qa_dir)
            # The gate's first check is its verdict on the reference. Without one (a gym the
            # gate skips, or a verifier this machine cannot run) the gym does not run here.
            judged = report.checks[0]
            if judged.status in ('skip', 'inconclusive'):
                why, *more = judged.details.splitlines()
                rest = f' [{len(more)} more lines in {path}]' if more else ''
                yield f'{name}: skipped: {why}{rest}'
                continue
            env = load_environment(name)
            reference = env.reference_solution or ''
            stub = stub_solution(reference)
            answers = {'reference': reference, 'empty': ''} | ({'shortcut': stub} if stub else {})
            runs = recorder.controls(name, env, answers)
            ran.append(name)
            outcomes = [f'{control} {_outcome(run)}' for control, run in zip(answers, runs)]
            if not stub:
                outcomes.append('shortcut not run (the reference has no function to stub)')
            yield f'{name}: QA {report.status} | {" | ".join(outcomes)}'
        (drill,) = recorder.controls(DRILL, _DRILL_GYM, {'reference': _DRILL_ANSWER})
        yield f'{DRILL}: reference {_outcome(drill)}'
        for log, name, trace in recorded:
            recorder.episode(log, name, trace)
            judged = trace.result if trace.has_verdict else None
            verdict = f'score {judged.score:.2f}' if judged else 'no verdict'
            listed = name or trace.provenance.env.name
            yield f'{listed}: {len(trace.steps)} recorded steps from {log.name}, {verdict}'
        if not recorded:
            fixture = recorder.fixture()
            scripted = len(fixture.steps)
            yield f'{FIXTURE}: {scripted} scripted steps, score {fixture.result.score:.2f}'
    finally:
        recorder.runner.shutdown()
    if ran:
        TaskSetStore(recorder.db).create(
            TaskSetCreate(
                name='Built-in gyms: QA controls',
                description=(
                    'The gyms that ship with DeepGym and run on this machine. Each control '
                    'answer was scored once and counts here twice: as a run (the reference or '
                    'a pasted solution) and as the trace of that run (agent "QA control: ...").'
                ),
                environments=ran,
            )
        )
    reports = len(list(qa_dir.glob('*.json')))
    traces = len(list(recorder.traces.glob('*.jsonl')))
    yield (
        f'{len(ran)} gyms ran, {len(names) - len(ran)} skipped. {out} holds '
        f'{recorder.runs.page({}, 0, 1).total} runs, {reports} QA reports and {traces} traces, '
        'and no jobs: a job needs a model agent.'
    )


def open_command(out: Path) -> str:
    """Return a shell command that serves DeepGym on the folder *out*.

    ``deepgym console`` always opens ``~/.deepgym/console.db``, so this starts the same app
    on the seeded files instead.
    """
    code = (
        'import uvicorn; from pathlib import Path; from deepgym.console.app import create_app; '
        f'out = Path({json.dumps(str(out))}); '
        'uvicorn.run(create_app(out / "console.db", out / "qa", trace_dir=out / "traces", '
        f'allowed_hosts=["127.0.0.1", "localhost"]), port={PORT})'
    )
    return shlex.join([sys.executable, '-c', code])


def main() -> None:
    """Seed the folder given by ``--out`` and print how to open DeepGym on it."""
    parser = argparse.ArgumentParser(description='Fill a folder with real local runs for DeepGym.')
    parser.add_argument(
        '--out',
        type=Path,
        default=Path('~/.deepgym/demo'),
        help='Folder that gets console.db, qa/ and traces/ (default: %(default)s)',
    )
    parser.add_argument('--force', action='store_true', help='Add to a folder that is not empty')
    parser.add_argument(
        '--trace',
        nargs=2,
        action='append',
        default=[],
        metavar=('LOG', 'NAME'),
        help=(
            'Replay an episode recorded for real in place of the demo fixture: its event log '
            "(a file written by dg.trace) and the name to list it under ('' keeps the gym name "
            'in the log). Repeat for more episodes.'
        ),
    )
    args = parser.parse_args()
    out = args.out.expanduser().resolve()
    if out.is_dir() and any(out.iterdir()) and not args.force:
        parser.error(f'{out} is not empty; pass --force to add to it')
    try:
        recorded = load_recorded([(Path(log).expanduser(), name) for log, name in args.trace], out)
    except ValueError as exc:
        parser.error(str(exc))
    start = time.perf_counter()
    for line in seed(out, recorded=recorded):
        print(line, flush=True)
    print(f'Seeded in {time.perf_counter() - start:.0f}s. Serve DeepGym on this data with:')
    print(f'  {open_command(out)}')
    print(f'then open http://127.0.0.1:{PORT}')


if __name__ == '__main__':
    main()
