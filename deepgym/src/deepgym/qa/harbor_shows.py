"""Tell what a wrong answer to a Harbor task does otherwise than the task's own solution.

Such an answer is a script, so there is no code to try an input with. Whoever wrote it can bring a
second script that shows the mistake: it tries what the answer left on the machine and prints what
comes out. It runs on a machine of the task's agents right after the answer, and on others after the
solution, after each other right answer that is known, and where nobody has done anything.
"""

from __future__ import annotations

import base64
import secrets
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.harbor.agent import DEFAULT_AGENT_TIMEOUT_S
from deepgym.harbor.environment import HarborEnvironment
from deepgym.models import RunResult
from deepgym.qa.answer_inputs import ANSWER, FIX, OLD, Printed, Shown, Watch
from deepgym.qa.control_files import input_beside
from deepgym.qa.evidence import error_line, short_why

if TYPE_CHECKING:
    from deepgym.core import DeepGym

_RUNS = 2
"""How often it runs on each machine. What is not the same both times shows nothing."""
_SECONDS = 120
"""For one run. It takes a second or two: one that runs into this does not end."""
_STOPPED = 'stopped'
"""What stands for the exit code of a run that timeout(1) had to stop. It ends with 124 then, and so
can a script by itself."""
_WHERE = {OLD: 'with the task untouched', FIX: "after the task's solution"}
"""Where a script runs, for a reader. Else it is after the answer with the name that is known."""


class _Showing(HarborEnvironment):
    """A task whose run is over when its agent is done. What that printed is the output."""

    def run_with_deepgym(self, dg: DeepGym, model_output: str, **kwargs: object) -> RunResult:
        agent = self.run_agent_phase(dg, model_output)
        if isinstance(agent, RunResult):
            return agent
        return RunResult(
            score=1,
            passed=True,
            output='it did not come to an end' if agent.timed_out else agent.output,
            stderr='',
            exit_code=agent.exit_code or 0,
            execution_time_ms=0,
            sandbox_id='',
        )


def printed_by(
    env: HarborEnvironment, dg: DeepGym, scripts: Sequence[str], more_s: float
) -> list[RunResult]:
    """Run each of *scripts* on a machine of the task's agents, with *more_s* seconds beside what an
    answer has. What it printed is the output of its result, and nothing is graded."""
    task = env.harbor_task
    seconds = (task.agent_timeout_sec or DEFAULT_AGENT_TIMEOUT_S) + more_s
    # Nor is what it leaves, so none of that is fetched.
    unused = {'agent_timeout_sec': seconds, 'artifacts': (), 'collect_hooks': ()}
    return dg.run_batch(_Showing.from_task(task.model_copy(update=unused)), scripts).results


def compare(
    env: HarborEnvironment,
    dg: DeepGym,
    asked: Mapping[str, tuple[str, str]],
    known: Mapping[str, str],
    watch: Watch = nullcontext,
) -> dict[str, Shown]:
    """Run the script that each answer in *asked* brings, by the answer's name that script and the
    answer: after nothing, after the solution, after that answer and after each other one that is
    *known*, by its name. Each has a machine of its own."""
    shown = {}
    for name, (show, answer) in asked.items():
        states = {OLD: 'true\n', FIX: env.reference_solution or '', ANSWER: answer, **known}
        mark = secrets.token_hex(16)  # No other line of the output begins so.
        scripts = [_script(state, text, show, mark) for state, text in states.items()]
        with watch(str(input_beside(Path(name)))):
            ran = printed_by(env, dg, scripts, _RUNS * _SECONDS)
        runs = dict(zip(states, ran, strict=True))
        shown[name] = _shown({state: _printed(run, mark) for state, run in runs.items()})
    return shown


def _shown(found: Mapping[str, Printed | str]) -> Shown:
    """What a script showed, by what was *found* on each machine (see :func:`_printed`)."""
    for state, why in found.items():
        if isinstance(why, str):
            where = _WHERE.get(state, f'after {state}')
            return Shown(problem=f'{where}, {why}', by_script=True)
    return Shown(printed=found, by_script=True)


def _script(state: str, text: str, show: str, mark: str) -> str:
    """A script that does what *text* does, and then runs *show* on what that left. For each run of
    it that prints a line: *mark*, the exit code, in base64 all output and the last line of the
    errors, and where *show* lies. If *text* fails, it ends there and says so: what that left tells
    nothing of an answer."""
    # The task's solution finds its folder only if a script begins with it.
    before = text if state == FIX else f'{_file("a", text)}bash "$a" > /dev/null 2>&1\n'
    in_base64 = "base64 | tr -d '\\n'"
    said = f'$(cat "$o" | {in_base64}) $(tail -n 1 "$e" | {in_base64})'
    return (
        f'{before}code=$?\n'
        '[ $code = 0 ] || { echo "which itself ended with exit $code"; exit 1; }\n'
        f'{_file("s", show)}o=$(mktemp) && e=$(mktemp) || exit 1\nlimit=\n'
        f'command -v timeout > /dev/null && limit="timeout {_SECONDS}"\n'
        f'for run in $(seq {_RUNS}); do\n'
        '  SECONDS=0\n  $limit bash "$s" > "$o" 2> "$e" < /dev/null\n  code=$?\n'
        f'  [ $code = 124 ] && [ $SECONDS -ge {_SECONDS} ] && code={_STOPPED}\n'
        f'  printf "\\n%s\\n" "{mark} $code {said} $s"\n'
        'done\n'
    )


def _file(name: str, text: str) -> str:
    """A line that writes *text* into a new file, whose path it puts into the variable *name*. If it
    can't, as after an answer that deletes /tmp, all ends there."""
    packed = base64.b64encode(text.encode()).decode()
    return f'{name}=$(mktemp) && echo \'{packed}\' | base64 -d > "${name}" || exit 1\n'


def _printed(run: RunResult, mark: str) -> Printed | str:
    """What a script of :func:`_script` says with its *mark* in what *run* printed, or why nothing
    is known of it."""
    if not run.has_verdict:
        return short_why(run)
    lines = [line.split(' ') for line in run.output.splitlines() if line.startswith(f'{mark} ')]
    if not lines:  # It did not get that far.
        return error_line(run.output) or f'all that ran there ended with exit {run.exit_code}'
    try:
        first, *others = [_run(*line[1:]) for line in lines]
    except (TypeError, ValueError):  # What the solution left running can print into a long line.
        others = []
    if len(others) < _RUNS - 1:
        return 'what it printed did not come back whole'
    return Printed(text=first[0], ended=first[1], steady=all(one == first for one in others))


def _run(code: str, out: str, err: str, path: str) -> tuple[str, bool]:
    """What one run printed, and whether it came to a good end, as for the input of a patch."""
    said, last = (base64.b64decode(part).decode(errors='replace').strip() for part in (out, err))
    if code == _STOPPED:
        said = f'{said}\n(no end after {_SECONDS} seconds)'
    elif code != '0':
        said = f'{said}\n(exit {code}{last and f": {last}"})'
    return said.strip().replace(path, 'the script'), code == '0'
