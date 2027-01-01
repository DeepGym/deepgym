"""Find the holes of a gym, and decide whether a repair closed them and did no harm.

The verifier has to grade each answer of a hole as the person said who settled it. No right answer
may have lost its full marks, no wrong one may have got them, and no case may be gone. The agent
asks the same gate during its session, so it hears which hole is still open.
"""

from __future__ import annotations

import json
from collections.abc import Container, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from deepgym.case_text import some, written_out
from deepgym.core import DeepGym
from deepgym.factory.approval import content_hashes, grading_files
from deepgym.factory.builder_checks import Reporter, anew
from deepgym.factory.builder_gate import GateNotRunError, qa_backend
from deepgym.factory.builder_start import NotReadyError
from deepgym.factory.check import static_checks
from deepgym.factory.repair_work import Hole, take
from deepgym.file_hashing import file_sha256
from deepgym.glossary import NO_VERDICT_REASONS
from deepgym.models import CONTROLS_DIR, MODEL_FAULT_ERRORS, Environment, RunResult
from deepgym.qa import QACheck, QAOptions, QAReport, run_qa
from deepgym.qa.answer_files import Said, answer_suffix, read_answers
from deepgym.qa.answer_inputs import compare
from deepgym.qa.answers import failure, to_settle
from deepgym.qa.checks import solved
from deepgym.qa.control_files import Control, input_beside, read_controls
from deepgym.qa.evidence import sandbox_failed
from deepgym.qa.failed_cases import failed_cases
from deepgym.qa.marks import UNSTEADY, Known, Marks, change, cost, known_answers, mark, marks
from deepgym.qa.outage import QAClient
from deepgym.qa.reach import wrong_place
from deepgym.qa.report import ANSWERS_CHECK, CONTROLS_CHECK, REPAIR_CHECK
from deepgym.qa.settled import word_on
from deepgym.registry import load_environment_dir

_LEFT_OUT = 'You do not get this answer, so what the verifier said of it is left out.'
_UNKNOWN = 'the sandbox failed on these answers, so nobody knows yet what the repair does to them'
_ONE_SCORE = {'must_zero': '0', 'must_score': 'what its name says'}
"""The kinds of controls that have to get one score, and how the agent hears of it."""


@dataclass(frozen=True)
class Before:
    """A gym before its repair."""

    gym: Path
    holes: tuple[Hole, ...]
    answers: tuple[Path, ...]
    """The folders of the answers that are kept for it."""
    known: tuple[Known, ...]
    """Those answers and its controls."""
    marks: Marks
    """What each of them got."""
    refused: tuple[QACheck, ...]
    """What ``deepgym check`` has against it already, which its verifier cannot change."""
    listed: str
    """The cases that each answer failed, for the agent."""


def look(gym: Path, folders: Sequence[Path], dg: DeepGym) -> Before:
    """Run QA on *gym* with the answers in *folders*, and find its holes.

    Raises:
        NotReadyError: If it has none, an answer still waits for a person to settle it, or the gym
            does not even accept its own fix here.
        ValueError: If it takes no answers.
        GateNotRunError: If the QA backend stopped working.
    """
    env = load_environment_dir(gym)
    suffix = answer_suffix(env)
    client = QAClient(dg)
    with qa_backend():
        report = run_qa(gym, client, QAOptions(reruns=0, answers=tuple(folders)))
    if report.outage:
        raise GateNotRunError(report.outage.why)
    checks = {check.name: check for check in report.checks}
    if not checks['reference_passes'].passed or wrong_place(report.checks):
        first = next(c for c in report.checks if c.status not in ('pass', 'skip'))
        raise NotReadyError(
            f'QA of {gym.name} does not get as far as its answers here. {first.name}: '
            f'{first.details}'
        )
    if ANSWERS_CHECK in checks and (waiting := to_settle(checks[ANSWERS_CHECK])):
        raise NotReadyError(
            f'These answers still wait for you to settle them: {", ".join(waiting)}. A repair '
            'closes only what a person has settled'
        )
    controls = read_controls(gym)[0]
    runs = checks[CONTROLS_CHECK].graded if CONTROLS_CHECK in checks else {}
    settled = [c for c in controls if c.label in runs and _is_settled(c, env.task)]
    found = [c for c in settled if _is_hole(c, runs[c.label])]
    if not found:
        if lost := [c.label for c in settled if sandbox_failed(runs[c.label])]:
            why = [f'{written_out(name)} ({failure(runs[name])})' for name in lost]
            raise NotReadyError(
                f'The sandbox failed on {", ".join(why)}, so nobody knows whether {gym.name} has '
                'something to repair. Run the command again'
            )
        raise NotReadyError(
            f'{gym.name} has nothing to repair: no answer that a person has settled gets other '
            'marks than they said'
        )
    answers = [answer for folder in folders for answer in read_answers(folder, suffix)]
    said = {answer.text: answer.said for answer in answers}
    asked = {c.label: (c.input, c.answer) for c in found if c.input}
    with qa_backend():
        shown = compare(env, client, asked, {})
    known = known_answers(answers, controls)
    holes = [Hole(c, runs[c.label], said.get(c.answer, Said()), shown.get(c.label)) for c in found]
    held = {hole.control.answer for hole in holes if hole.held_back}
    left_out = {control.label for control in controls if control.answer in held}
    left_out |= {answer.name for answer in answers if answer.text in held}
    return Before(
        gym=gym,
        holes=tuple(holes),
        answers=tuple(folders),
        known=tuple(known),
        marks=marks(report, grading_files(gym), known),
        refused=tuple(check for check in static_checks(gym) if check.status == 'fail'),
        listed=_listed(report, left_out),
    )


def _listed(report: QAReport, left_out: Container[str]) -> str:
    """The cases that each answer failed by the *report*, without the answers *left_out*, which the
    agent does not get: the verifier gave them full marks, and what it said can repeat them."""
    checks = [
        check.model_copy(
            update={
                'graded': {name: run for name, run in check.graded.items() if name not in left_out}
            }
        )
        for check in report.checks
    ]
    return failed_cases(report.model_copy(update={'checks': checks}))


def _is_settled(control: Control, task: str) -> bool:
    """Whether a person has settled the *control*, for the *task* as it is."""
    word = word_on(control.answer, task, [control])
    return word is not None and not word.outdated


def _is_hole(control: Control, run: RunResult) -> bool:
    """Whether *run* says otherwise than the person who has settled the *control*."""
    return run.has_verdict and solved(run) != (control.kind == 'must_pass')


class _Silent(QAClient):
    """One that grades the answers in *held*, and says nothing of what the verifier said of them: it
    can repeat what it was given. *held* has the ``# expect:`` texts of each one's controls."""

    def __init__(self, dg: DeepGym, held: Mapping[str, Sequence[str]]) -> None:
        super().__init__(dg)
        self._held = held

    def run_batch(
        self, env: Environment, outputs: Sequence[str], **options: object
    ) -> SimpleNamespace:
        results = super().run_batch(env, outputs, **options).results
        return SimpleNamespace(results=list(map(self._heard, outputs, results)))

    def run(self, env: Environment, output: str) -> RunResult:
        return self._heard(output, super().run(env, output))

    def _heard(self, answer: str, run: RunResult) -> RunResult:
        if answer not in self._held:
            return run
        got, known = mark(run, right=False), run.error_type
        said = '\n'.join([run.output, *(case.error or '' for case in run.cases or [])])
        if known not in {None, *NO_VERDICT_REASONS, *MODEL_FAULT_ERRORS}:
            known = 'verifier_error'  # A verifier can give any text as that.
        return RunResult(
            score=float(got == 'full'),
            passed=got == 'full',
            output='\n'.join([_LEFT_OUT, *(text for text in self._held[answer] if text in said)]),
            stderr='',
            exit_code=0 if run.has_verdict else 2,
            execution_time_ms=0.0,
            sandbox_id='',
            error_type=known if got == 'none' else None,
        )


def gate_repair(
    before: Before, made: Path, dg: DeepGym, *, for_agent: bool = False, runs: Reporter = anew
) -> QAReport:
    """Make *made*, the copy that the agent worked on, the repaired gym, and run QA on it, with a
    check of the repair itself. A report *for_agent* does not say what the verifier said of the
    answers that the agent does not get. *runs* gives any other one.

    Raises:
        ValueError: If its metadata.json is none.
        GateNotRunError: If the QA backend stopped working.
    """
    besides = take(made, before.gym)
    # What `deepgym check` refuses, a person who takes the gym over could not use.
    known = {(check.name, check.details) for check in before.refused}
    static = [check for check in static_checks(made) if (check.name, check.details) not in known]
    if any(check.status == 'fail' for check in static):
        details = f'not decided, as deepgym check refuses the gym{_left_as_it_was(besides)}'
        repair = QACheck(name=REPAIR_CHECK, status='inconclusive', details=details)
        return QAReport.from_run(made.name, [repair, *static])
    controls = read_controls(before.gym)[0]
    held = {
        hole.control.answer: [
            c.expect for c in controls if c.expect and c.answer == hole.control.answer
        ]
        for hole in before.holes
        if hole.held_back
    }

    def run() -> QAReport:
        client = _Silent(dg, held) if for_agent else QAClient(dg)
        left_out = _leave_out(made, held) if for_agent else ''
        options = QAOptions(mutants=True, answers=before.answers)
        with qa_backend():
            report = run_qa(made, client, options)
        if report.outage:
            raise GateNotRunError(report.outage.why)
        repair = _repair_check(before, made, report, besides)
        repair = repair.model_copy(update={'details': repair.details + left_out})
        checks = [repair, *static, *report.checks]
        return client.noted(QAReport.from_run(made.name, checks))

    if for_agent and held:  # It hears less than the last check says.
        return run()
    answers = [
        {path.name: file_sha256(path) for path in sorted(folder.iterdir()) if path.is_file()}
        for folder in before.answers
    ]
    return runs(json.dumps([made.name, content_hashes(made), besides, answers]), static, run)


def _leave_out(made: Path, held: Container[str]) -> str:
    """Take out of *made* each control whose answer is *held* and that has to get one score, and say
    so. Without a word of the verifier on it nobody can tell the agent which part of the marks it
    got, or whether the 0 of a shortcut is another than that of doing nothing."""
    left = [c for c in read_controls(made)[0] if c.kind in _ONE_SCORE and c.answer in held]
    for control in left:
        file = made / CONTROLS_DIR / control.label
        for part in {file, input_beside(file)}:  # Its input goes with it.
            part.unlink(missing_ok=True)
    if not left:
        return ''
    names = some([control.label for control in left])
    score = ' or '.join(dict.fromkeys(_ONE_SCORE[control.kind] for control in left))
    return (
        f'. Not run here, as you do not get it: {names}. The last check does, and it must score '
        f'{score}'
    )


def _repair_check(before: Before, made: Path, report: QAReport, besides: Sequence[str]) -> QACheck:
    """Whether each hole is closed and nothing is lost. *besides* is what was not taken."""
    now = marks(report, grading_files(made), before.known)
    did = change(before.marks, now, before.known)
    runs = next((c.graded for c in report.checks if c.name == CONTROLS_CHECK), {})
    holes = [hole.control for hole in before.holes]
    labels = {control.label for control in holes}
    still = [why for control in holes if (why := _still_open(control, runs.get(control.label)))]
    harm = [f'still open: {", ".join(map(written_out, still))}'] if still else []
    harm += cost(did, labels)
    more = f'. New cases: {did.more}' if did.more else ''
    kept = f'. Right answers that still have full marks: {did.kept}' if did.kept else ''
    lost = [n for check in report.checks for n, run in check.graded.items() if sandbox_failed(run)]
    unknown = [f'{_UNKNOWN}: {", ".join(map(written_out, lost))}'] if lost else []
    details = '; '.join([*harm, *unknown]) or f'holes closed: {len(holes)}{more}{kept}'
    if did.unsteady:
        details += f'. {UNSTEADY}'
    details += _other_words(before.gym, made) + _left_as_it_was(besides)
    status = 'fail' if harm else 'inconclusive' if lost else 'pass'
    return QACheck(name=REPAIR_CHECK, status=status, details=details)


def _other_words(gym: Path, made: Path) -> str:
    """Name each control of *gym* whose runs have to say something else in *made*, for the end of a
    line. The new text can be right, or say nothing any more: a person has to see it."""
    now = {control.label: control.expect for control in read_controls(made)[0]}
    other = [
        f'{written_out(control.label)} {now[control.label]!r}, before {control.expect!r}'
        for control in read_controls(gym)[0]
        if control.expect != now.get(control.label, control.expect)  # The agent may not get it.
    ]
    return f'. Changed "# expect:" lines: {"; ".join(other)}' if other else ''


def _left_as_it_was(besides: Sequence[str]) -> str:
    """Name what was not taken of the agent's work, for the end of a line."""
    return f'. Not taken, as a repair leaves it as it was: {some(besides)}' if besides else ''


def _still_open(control: Control, run: RunResult | None) -> str:
    """Name the *control*, and why its hole is open after *run*. Nothing if it is closed, or if
    nobody knows, as the sandbox failed."""
    right = control.kind == 'must_pass'
    if run is None:
        return f'{control.label} (it was not graded)'
    if sandbox_failed(run):
        return ''
    got = mark(run, right=right)
    if got == ('full' if right else 'less'):
        return ''
    if got == 'none':
        return f'{control.label} (the verifier breaks on it, or it does not end: {failure(run)})'
    return f'{control.label} ({"less than " if right else ""}full marks)'
