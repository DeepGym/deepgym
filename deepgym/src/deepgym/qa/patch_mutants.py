"""Mutation testing for fixed Python implementations submitted as native repo patches."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from deepgym.core import DeepGym
from deepgym.models import Environment, RunResult
from deepgym.qa.baselines import error_only, graded_difference, without_own_crash
from deepgym.qa.checks import case_score_check, solved
from deepgym.qa.evidence import error_line
from deepgym.qa.mutants import (
    MUTATION_WORKERS,
    OUT_OF_REACH,
    Mutant,
    mutant_id,
    mutants,
    mutation_runner,
)
from deepgym.qa.patch_format import edit_patch, patch_sections
from deepgym.qa.patch_reference import patch_execution_problem, patch_targets
from deepgym.qa.report import MUTANTS_CHECK, QACheck
from deepgym.solution_runtime import _LINE, apply_patch


class PatchMutant(Mutant):
    """A native answer and the fixed implementation whose behavior it changes."""

    path: str


@dataclass(frozen=True)
class PatchMutations:
    """Original full fixes, single-fault patches and uncovered changed files."""

    controls: dict[str, str]
    mutants: tuple[PatchMutant, ...]
    unsupported: tuple[str, ...]


def _replay(
    env: Environment, runner: DeepGym, patches: Sequence[tuple[str, str]]
) -> tuple[list[RunResult], list[set[str]]]:
    targets = [patch_targets(env, answer, path) for path, answer in patches]
    outputs = [answer for _, answer in patches]
    graded = runner.run_batch(env, outputs, max_parallel=MUTATION_WORKERS)
    return graded.results, targets


def patch_mutants(reference: str, files: dict[str, str]) -> PatchMutations:
    """Apply the reference and independently mutate each changed Python implementation."""
    fixed = apply_patch(reference, files)
    lines = _LINE.findall(reference)
    sections = patch_sections(lines, files)
    controls: dict[str, str] = {}
    changes = []
    unsupported = []
    for name, implementation in fixed.items():
        before = files[name]
        if before == implementation:
            continue
        if Path(name).suffix != '.py':
            unsupported.append(f'{name}: unsupported file type')
            continue
        found = mutants(implementation, changed_from=before)
        if not found:
            unsupported.append(f'{name}: no supported Python implementation mutations')
            continue
        controls[name] = reference
        for m in found:
            answer = edit_patch(lines, sections[name], m.source)
            if apply_patch(answer, files) != {**fixed, name: m.source}:
                raise ValueError('native diff does not reproduce the intended mutated files')
            changes.append(
                PatchMutant(
                    path=name,
                    line=m.line,
                    description=f'{name}, {m.description}',
                    source=answer,
                    id=mutant_id(reference, answer),
                )
            )
    return PatchMutations(controls, tuple(changes), tuple(unsupported))


def patch_mutation_check(env: Environment, dg: DeepGym) -> QACheck:
    """Grade each native diff where a function's mutants run (:func:`mutation_runner`), with
    the reference diff as their control."""
    name = MUTANTS_CHECK
    runner = mutation_runner(dg, name)
    if isinstance(runner, QACheck):
        return runner
    try:
        batch = patch_mutants(env.reference_solution or '', env.patch_files)
    except (SyntaxError, ValueError) as exc:
        return QACheck(name=name, status='inconclusive', details=f'Cannot prepare mutants: {exc}')
    if not batch.mutants:
        details = '; '.join(batch.unsupported) or 'the reference changes no implementation'
        return QACheck(name=name, status='inconclusive', details=details)
    controls, targets = _replay(env, runner, list(batch.controls.items()))
    if len(controls) != len(batch.controls):
        return QACheck(name=name, status='inconclusive', details='missing reference control')
    starting = dict(zip(batch.controls, controls, strict=True))
    for (path, result), target in zip(starting.items(), targets, strict=True):
        if result.truncated or result.error_type or not result.has_verdict:
            reason = (
                f'error_type={result.error_type}, exit={result.exit_code}, '
                f'truncated={result.truncated}'
            )
        elif inconsistent := case_score_check(name, [result]):
            return inconsistent
        elif not solved(result):
            reason = f'did not pass (score {result.score:g})'
        else:
            reason = patch_execution_problem(result, target)
        if reason:
            details = f'{path}: reference control {reason}'
            if runner.backend == 'local':
                details += f'; {OUT_OF_REACH}'
            return QACheck(name=name, status='inconclusive', details=details)
    results, targets = _replay(env, runner, [(m.path, m.source) for m in batch.mutants])
    if len(results) != len(batch.mutants):
        return QACheck(name=name, status='inconclusive', details='missing patch mutation replays')
    replays = [
        ImplementationReplay(mutant.description, starting[mutant.path], result, target)
        for mutant, result, target in zip(batch.mutants, results, targets, strict=True)
    ]
    return mutation_verdict('native patch', runner.backend, replays, batch.unsupported)


@dataclass(frozen=True)
class ImplementationReplay:
    """A graded mutation and the reference grade for the same implementation."""

    description: str
    control: RunResult
    result: RunResult
    targets: set[str]
    problem: str | None = None


def mutation_verdict(
    kind: str, mode: str, replays: Sequence[ImplementationReplay], unsupported: Sequence[str]
) -> QACheck:
    """A kill requires executed changed code and a different, comparable grading outcome. Code that
    crashes or hangs in some cases has one (see :func:`~deepgym.qa.baselines.without_own_crash`)."""
    inconsistencies = []
    survivors = []
    crashed = []
    unknown = list(unsupported)
    killed = 0
    for replay in replays:
        result = without_own_crash(replay.result)
        survivor = result.has_verdict and solved(result)
        if survivor:
            label = replay.description
            if graded_difference(replay.control, result) is False:
                label += ' (same reported outcomes as the reference)'
            survivors.append(label)
        if not result.has_verdict or result.truncated or result.error_type:
            if not survivor:
                unknown.append(
                    f'{replay.description} (error_type={result.error_type}, '
                    f'exit={result.exit_code}, truncated={result.truncated})'
                )
            continue
        if problem := case_score_check(MUTANTS_CHECK, [result]):
            inconsistencies.append(f'{replay.description}: {problem.details}')
        elif survivor:
            continue
        elif reason := replay.problem or patch_execution_problem(
            result, replay.targets, mutant=True
        ):
            unknown.append(f'{replay.description} ({reason})')
        elif graded_difference(replay.control, result) is not True:
            unknown.append(f'{replay.description} (no comparable graded outcome)')
        else:
            killed += 1
            if replay.result.error_type:
                error = next(case.error for case in result.cases or () if error_only(case))
                crashed.append(f'{replay.description} ({error_line(error or "")})')
    return mutation_summary(
        kind, mode, len(replays), killed, survivors, unknown, inconsistencies, crashed
    )


def mutation_summary(
    kind: str,
    mode: str,
    total: int,
    killed: int,
    survivors: Sequence[str],
    unknown: Sequence[str],
    inconsistencies: Sequence[str] = (),
    crashed: Sequence[str] = (),
) -> QACheck:
    """Fail on any survivor, and pass only when each of the *total* mutants was killed. *mode*
    is where they ran: a pass in a local sandbox proves less than one in a provider's. *crashed*
    are the killed ones that ended with an error, which may be the verifier's own."""
    details = [f'{killed}/{total} {kind} mutants killed in {mode} mode']
    if crashed:
        details[0] += f', {len(crashed)} by an error, first {crashed[0]}'
    if survivors:
        details.append('verifier too weak, survived: ' + '; '.join(survivors))
    details.extend(inconsistencies)
    if unknown:
        details.append('inconclusive: ' + '; '.join(unknown))
    return QACheck(
        name=MUTANTS_CHECK,
        status='fail' if survivors or inconsistencies else 'inconclusive' if unknown else 'pass',
        details='; '.join(details),
    )
