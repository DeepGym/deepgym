"""Grade the wrong versions of the data files a multi-turn reference writes.

The verifier kills a data mutant by grading it below full marks, and the mutant survives
on full marks. Where a verifier pays each value on its own, a report with one wrong value
still earns part of the reward. A replay that got no verdict proves nothing. Every value
in the file has to matter to the grade: leave out of the reference what the verifier does
not grade.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from deepgym.core import DeepGym
from deepgym.models import Action, MultiTurnEnvironment, RunResult, Trajectory
from deepgym.qa.artifact_mutants import artifact_mutants
from deepgym.qa.checks import case_score_check, replay_problem, solved
from deepgym.qa.episode_mutants import reference_writes, replay_write, unsolved
from deepgym.qa.patch_mutants import mutation_summary
from deepgym.qa.report import MUTANTS_CHECK, QACheck

_NO_VALUE = (
    'holds no value QA can change (a number in a JSON, .jsonl, .csv, .tsv, .txt or .md '
    'file, or a string, a true or false or the place of a value in JSON or a table)'
)


@dataclass
class _Tally:
    """How the data mutants of one check fared, in the lines its summary prints."""

    killed: int = 0
    survivors: list[str] = field(default_factory=list)
    inconsistencies: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        """How many mutants were judged."""
        return self.killed + len(self.survivors) + len(self.inconsistencies) + len(self.unknown)

    def judge(
        self,
        what: str,
        actions: Sequence[Action],
        trajectory: Trajectory | None,
        result: RunResult,
    ) -> None:
        """Count the replay of one mutant: killed below full marks, a survivor on them.

        An error that the wrong file itself caused is a grade like any other. A replay that
        got no verdict, was cut short or did not run as written proves nothing.
        """
        if not result.has_verdict or result.truncated:
            reason = (
                f'error_type={result.error_type}, exit={result.exit_code}, '
                f'truncated={result.truncated}'
            )
            self.unknown.append(f'{what} ({reason})')
        elif problem := case_score_check(MUTANTS_CHECK, (result,)):
            self.inconsistencies.append(f'{what}: {problem.details}')
        elif solved(result):
            self.survivors.append(what)
        elif reason := replay_problem(actions, trajectory):
            self.unknown.append(f'{what} ({reason})')
        else:
            self.killed += 1

    def verdict(self, mode: str, uncovered: Sequence[str] = ()) -> QACheck:
        """Pass when every mutant was killed and no file is left *uncovered*."""
        unknown = [*self.unknown, *uncovered]
        return mutation_summary(
            'data', mode, self.total, self.killed, self.survivors, unknown, self.inconsistencies
        )


def _skipped(why: str) -> QACheck:
    return QACheck(name=MUTANTS_CHECK, status='skip', details=why)


def artifact_episode_check(env: MultiTurnEnvironment, dg: DeepGym, control: RunResult) -> QACheck:
    """Replay the reference once for each mutant of each data file it writes.

    A mutant is the reference's own actions with one value changed in a file. Only a
    reference that acts with write_file alone is replayed: after a command, a click or a
    tool call QA cannot tell what a file holds in the end, and a command could run a
    changed file. QA takes what it replays for data and not for a program, so the replays
    use the backend that ran the reference. A verifier that runs an answer file would run
    a changed one there too.

    Args:
        env: An environment whose reference writes data and no code.
        dg: The client that ran the reference.
        control: A reference replay on *dg*.

    Returns:
        The mutation check; 'skip' when QA can make no wrong version of what the
        reference delivers.
    """
    writes, others = reference_writes(env)
    if others:
        kinds = ', '.join(dict.fromkeys(others))
        return _skipped(
            f'QA can make no wrong version of what a {kinds} action writes, and it replays '
            'no changed file that such an action could run'
        )
    if check := unsolved(control):
        return check
    actions = env.reference_actions or []
    tally = _Tally()
    uncovered = []
    for path, index in writes.items():
        judged = tally.total
        for mutant in artifact_mutants(actions[index].content, path):
            altered, trajectory, result = replay_write(env, dg, index, mutant.source)
            tally.judge(f'{path}, {mutant.description}', altered, trajectory, result)
        if tally.total == judged:
            uncovered.append(f'{path} {_NO_VALUE}')
    if not tally.total:
        why = 'QA can make no wrong version of what the reference writes'
        return _skipped('; '.join([why, *uncovered]))
    return tally.verdict(dg.backend, uncovered)
