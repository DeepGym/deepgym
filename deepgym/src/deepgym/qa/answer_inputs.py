"""Tell what the input of a wrong answer shows, from what it prints in several states of the code.

Whoever wrote the answer says that it is wrong, and gives an input on which it differs from the
fix. That alone proves nothing: two right answers can differ as well. So the input also runs with
the code before the fix, and with every other right answer that is known. All of it runs in the
judge, as solutions do.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import zipfile
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

from deepgym.models import CONTROLS_DIR, Environment
from deepgym.qa.control_files import input_beside
from deepgym.qa.evidence import short_why
from deepgym.solution_runtime import apply_patch

if TYPE_CHECKING:
    from deepgym.core import DeepGym

OLD, FIX, ANSWER = 'the old code', 'the fix', 'the answer'
"""The states of the code that each input runs in, beside the other right answers."""

Watch = Callable[[str], AbstractContextManager[object]]
"""Gives a context manager for the input that runs, such as ``mine/off_by_one.py``, which is entered
while it does. So a display can say what a long check waits for."""

_OPEN = f'{CONTROLS_DIR}/open/'
_JUDGE = Path(__file__).parents[1] / '_input_judge.py'
_RUNS = 5
_SECONDS = 120
"""For one run. An input takes a second or two: one that runs into this does not end."""
_COPYING_SECONDS = 60
"""For one fresh copy of the code."""

Meaning = Literal['nothing', 'against', 'unclear', 'alone', 'hole', 'changed', 'fix', 'question']
"""What an input shows of a wrong answer that got full marks.

* nothing: it prints the same with the fix.
* against: the same, but another right answer prints something else.
* unclear: it prints something else from run to run, fails with the fix itself, or gave no result.
* alone: no other right answer is known that could tell.
* hole: only this answer differs. The old code and every other right answer print what the fix does.
* changed: the same, but for the old code. So it is a hole if the task asks for this change.
* fix: the other right answers agree with each other, and not with the fix.
* question: another right answer differs from the fix too.
"""


_IN_SHORT: dict[Meaning, str] = {
    'nothing': 'on its input it does what the fix does',
    'against': 'on its input another right answer differs from the fix: look at the fix',
    'alone': 'on its input it differs from the fix',
    'hole': 'looks like a hole in the verifier: on its input it breaks what worked before',
    'changed': 'looks like a hole in the verifier, if the task asks for what its input shows',
    'fix': 'on its input the other right answers agree against the fix',
    'question': 'on its input another right answer differs from the fix too',
}
"""Each of them but *unclear*, which has several reasons, for a line of the report."""
_BY_A_SCRIPT = (
    ('on its input', 'by its .show.sh'),
    ('its input', 'its .show.sh'),
    ('Its input', 'Its .show.sh'),
    ('this input', 'this script'),
    ('the code before the fix', 'the untouched task'),
    ('the fix', "the task's solution"),
    ('The fix', "The task's solution"),
)
"""What to say of a Harbor task in the place of these words, in this order."""


class Printed(BaseModel):
    """What an input printed in one state of the code."""

    model_config = ConfigDict(frozen=True)

    text: str
    ended: bool
    """Whether it came to a good end."""
    steady: bool
    """Whether each run printed the same."""


class Shown(BaseModel):
    """What an input printed in each state: :data:`OLD`, :data:`FIX`, :data:`ANSWER` and, by their
    names, the other right answers. Or the *problem*, if nothing is known of that."""

    model_config = ConfigDict(frozen=True)

    printed: dict[str, Printed] = {}
    problem: str = ''
    by_script: bool = False
    """Whether a script did it for an answer to a Harbor task (:mod:`deepgym.qa.harbor_shows`)."""

    def told(self, words: str) -> str:
        """*words* of ours on an input and a fix, or the same on what a script shows."""
        for ours, script in _BY_A_SCRIPT if self.by_script else ():
            words = words.replace(ours, script)
        return words

    @property
    def others(self) -> dict[str, Printed]:
        """What it printed with the other right answers. One settled as open is none."""
        states = self.printed.items()
        return {k: v for k, v in states if k not in (OLD, FIX, ANSWER) and not k.startswith(_OPEN)}

    @property
    def differing(self) -> list[str]:
        """The other right answers with which it does not print what it prints with the fix."""
        return [name for name, seen in self.others.items() if seen != self.printed[FIX]]

    @property
    def meaning(self) -> Meaning:
        """What it shows, see :data:`Meaning`."""
        if self.problem:
            return 'unclear'
        fix, answer = self.printed[FIX], self.printed[ANSWER]
        if not (fix.ended and fix.steady and answer.steady):
            return 'unclear'
        others = list(self.others.values())
        if answer == fix:
            against = any(seen.steady and seen != fix for seen in others)
            return 'against' if against else 'nothing'
        if not others:
            return 'alone'
        if not self.differing:
            return 'hole' if self.printed[OLD] == fix else 'changed'
        agree = len(others) > 1 and others[0].steady and all(seen == others[0] for seen in others)
        return 'fix' if agree else 'question'

    @property
    def in_short(self) -> str:
        """The same for a line of the report."""
        if self.meaning != 'unclear':
            return self.told(_IN_SHORT[self.meaning])
        if self.problem:
            return f'{self.told("its input")} gave no result: {self.problem}'
        if not self.printed[FIX].ended:
            return self.told('its input fails with the fix itself')
        return self.told('its input prints something else from run to run')


def compare(
    env: Environment,
    dg: DeepGym,
    asked: Mapping[str, tuple[str, str]],
    known: Mapping[str, str],
    watch: Watch = nullcontext,
) -> dict[str, Shown]:
    """Run the input of each answer in *asked*, by its name a script and a patch, with the old code,
    the fix, that answer and each other answer that is *known*, by its name. A known one whose patch
    does not apply to the files of *env* is left out, and so is one that makes the same code as
    another."""
    if not asked:
        return {}
    code = Code({name: text.encode() for name, text in env.patch_files.items()})
    try:
        states = {OLD: {}, FIX: code.changed(env.reference_solution or '')}
    except ValueError as exc:
        return dict.fromkeys(asked, Shown(problem=f'the fix does not apply: {exc}'))
    for name, patch in known.items():
        with contextlib.suppress(ValueError):
            changed = code.changed(patch)
            if changed not in states.values():  # The fix once more, say, is no other answer.
                states[name] = changed
    shown: dict[str, Shown] = {}
    inputs = {}
    for name, (script, patch) in asked.items():
        try:
            inputs[name] = (script, {**states, ANSWER: code.changed(patch)})
        except ValueError as exc:
            # It has full marks all the same: a verifier may read the diff and never apply it.
            shown[name] = Shown(problem=f'the answer does not apply to the code ({exc})')
    if inputs:
        shown |= code.show(env, dg, inputs, watch)
    return shown


class Code:
    """The code that a gym's answers change: *files*, by the names that a patch uses."""

    def __init__(self, files: Mapping[str, bytes]) -> None:
        packed = io.BytesIO()
        self._texts: dict[str, str] = {}
        with zipfile.ZipFile(packed, 'w', zipfile.ZIP_DEFLATED) as archive:
            for name, data in files.items():
                archive.writestr(name, data)
                try:
                    self._texts[name] = data.decode('utf-8')
                except UnicodeDecodeError:
                    continue  # No patch changes such a file, but an input may read it.
        self._packed = base64.b64encode(packed.getvalue()).decode('ascii')

    def changed(self, patch: str) -> dict[str, str]:
        """The files that *patch* changes, with their new text.

        Raises:
            ValueError: If it does not apply.
        """
        patched = apply_patch(patch, self._texts)
        return {name: text for name, text in patched.items() if text != self._texts[name]}

    def show(
        self,
        env: Environment,
        dg: DeepGym,
        inputs: Mapping[str, tuple[str, Mapping[str, dict[str, str]]]],
        watch: Watch,
    ) -> dict[str, Shown]:
        """Run each of *inputs*, by the name of its answer a script and by name the files that a
        state of the code changes, in the judge that *env* has."""
        asked = [
            json.dumps({'input': script, 'states': states, 'runs': _RUNS, 'seconds': _SECONDS})
            for script, states in inputs.values()
        ]
        names = dict(zip(asked, inputs, strict=True))
        most = max((len(states) for _, states in inputs.values()), default=0)
        judge = env.with_verifier(
            _JUDGE.read_text(encoding='utf-8'),
            verifier_mode='verify_function',
            test_cases=None,
            support_files={'code.zip.txt': self._packed},
            # Each run has a limit of its own, so this one is never reached.
            timeout=most * _RUNS * (_SECONDS + _COPYING_SECONDS),
        )
        ran = dg.run_batch(
            judge, asked, watch=lambda one: watch(str(input_beside(Path(names[one]))))
        )
        return {
            name: Shown(printed=json.loads(run.output))
            if run.has_verdict and run.passed
            else Shown(problem=short_why(run))
            for name, run in zip(inputs, ran.results, strict=True)
        }
