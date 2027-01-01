"""The checks of one build: those that its agent asks for, and the last one. What they have shown
already, that does not run again."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from deepgym.qa import QACheck, QAReport

Reporter = Callable[[str, Sequence[QACheck], Callable[[], QAReport]], QAReport]
"""Gives a gate the report on a gym. It gets everything that the report hangs on as a text, the
checks that run nothing, and what runs the others."""


def anew(files: str, static: Sequence[QACheck], run: Callable[[], QAReport]) -> QAReport:
    """*run* the checks, whatever is known of the *files*."""
    return run()


class Checks:
    """What the checks of one build have shown, for its *mode*.

    Only this process holds it, where the agent can write nothing. So a build that goes on after a
    stop knows nothing of the checks before that.
    """

    def __init__(self, mode: str) -> None:
        self._mode = mode
        self._reports: dict[str, QAReport | None] = {}
        """By files: the last report on them, or None if one of their checks did not pass."""
        self._unsteady = False
        """Whether an answer to any gym scored otherwise from run to run, or the reference may
        have."""

    def asked(self, files: str, static: Sequence[QACheck], run: Callable[[], QAReport]) -> QAReport:
        """*run* the checks that the agent asks for, and keep what they say of these *files*."""
        against = files in self._reports and self._reports[files] is None
        self._reports[files] = None  # It can end with an error.
        report = run()
        self._unsteady |= any(
            c.unsteady or (c.name == 'deterministic' and not c.passed) for c in report.checks
        )
        if report.passed and not against:
            self._reports[files] = report
        return report

    def last(
        self, again: str, files: str, static: Sequence[QACheck], run: Callable[[], QAReport]
    ) -> QAReport:
        """The report on the gym that the build delivers, after a line that says whether its checks
        run now. They do not if they all passed on exactly these *files* before, and never did
        otherwise. *again* is the command that runs them all the same."""
        known = self._reports.get(files)
        # A gym's code runs as this process does with --mode local, so nothing is known there.
        if known is None or self._unsteady or self._mode == 'local':
            now = f'DeepGym checks it now, with --mode {self._mode}. That can take many minutes.'
            print(now, flush=True)
            return run()
        print(
            f'DeepGym checked exactly these files at {known.created_at.astimezone():%H:%M}, with '
            f'--mode {self._mode}, and they passed. It does not run that again. To run it all the '
            f'same: {again}',
            flush=True,
        )
        checks = {check.name: check for check in [*known.checks, *static]}
        return known.model_copy(update={'checks': [*checks.values()]}).redacted()
