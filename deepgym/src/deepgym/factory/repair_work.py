"""What an agent gets to repair a gym, and what is taken of its work.

A hole is an answer that a person has settled and the verifier grades otherwise: a wrong one with
full marks, or a right one with less. Of a wrong one the agent gets the input that shows its mistake
and not the answer, so that no case fits only this answer. Of what it leaves, the verifier with its
helpers and new controls count. The task, the code that a solver gets, the fix and the answer of
every control that was there stay as they were.
"""

from __future__ import annotations

import filecmp
import json
import shutil
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from deepgym.case_text import written_out
from deepgym.json_reading import read_json
from deepgym.models import CONTROLS_DIR, RunResult, is_control
from deepgym.qa.answer_files import Said
from deepgym.qa.answer_inputs import Shown
from deepgym.qa.answer_questions import mistake, printed
from deepgym.qa.control_files import SETTLED, Control, input_beside, parts
from deepgym.qa.equivalent import EQUIVALENT_FILE
from deepgym.qa.failed_cases import told_run
from deepgym.registry import listed_support_files, support_file_paths

HOLES = 'HOLES.md'
"""The file at the top of the workspace that says what to repair. ``holes/`` beside it has the
inputs, by number."""
_BEFORE = 'BEFORE.txt'
"""The file beside it that lists the cases that each answer failed before the repair."""
_CHECKED = f"""# What each answer gets now

DeepGym has just graded every answer with exactly these files. `{_BEFORE}` lists the cases that
each one failed, and why, in the form in which `deepgym qa` lists them after your repair. So you
need no `deepgym qa` before you change something."""
_ITS_OWN = ('support_files', 'timeout', 'case_timeout')
"""What a repair may change in metadata.json: the verifier's helpers and its time."""
_MENDED = ('verifier.py', EQUIVALENT_FILE)
"""The files that a repair may write, besides the verifier's helpers and controls."""
_STAYS = ('task.md', 'reference_solution.', 'repo/')
"""How the files begin that a repair never changes, also if the verifier uses them."""


@dataclass(frozen=True)
class Hole:
    """An answer that a person has settled and the verifier grades otherwise."""

    control: Control
    run: RunResult
    """What the verifier gave it."""
    said: Said
    """What its author says of it, if that is known here."""
    shown: Shown | None
    """What its input prints, if it has one."""

    @property
    def held_back(self) -> bool:
        """Whether the agent gets its input, and not the answer."""
        return self.control.kind == 'must_fail' and bool(self.control.input)

    @property
    def no_proof(self) -> str:
        """Why its input does not show the mistake here. Empty if it does."""
        if self.shown is None or self.shown.meaning not in ('nothing', 'against', 'unclear'):
            return ''
        return written_out(self.shown.in_short)


def lay_out(gym: Path, holes: Sequence[Hole], listed: str, workspace: Path) -> None:
    """Write into *workspace* what the agent gets: a copy of *gym* under ``envs/``, without the
    answers that are held back, what is known of each of its *holes*, and the cases that its answers
    failed, as *listed*. What is hidden at the top of the gym, such as an ``.env`` with keys, is no
    part of one either."""
    copy = workspace / 'envs' / gym.name
    shutil.copytree(gym, copy)
    held = [hole.control.answer for hole in holes if hole.held_back]
    # Somebody may keep their answers in the gym, or tell of them in a note or in JSON.
    forms = [form.encode() for text in held for form in (text, json.dumps(text)[1:-1])]
    needed = {'verifier.py', 'task.md', *_helpers(gym, _metadata(gym))}
    for rel in _files(copy):
        if rel in needed or rel.startswith('reference_solution.'):  # An answer can be half the fix.
            continue
        data = (copy / rel).read_bytes() if forms else b''
        if rel.startswith('.') or any(form in data for form in forms):
            (copy / rel).unlink()
    (workspace / 'holes').mkdir()
    told = []
    for number, hole in enumerate(holes, 1):
        answer = copy / CONTROLS_DIR / hole.control.label
        shown = f'envs/{gym.name}/{CONTROLS_DIR}/{hole.control.label}'
        if hole.held_back:
            answer.unlink(missing_ok=True)
            input_beside(answer).unlink()
            shown = f'holes/{number}.py'
            (workspace / shown).write_text(hole.control.input, encoding='utf-8')
        told.append('\n'.join(_told(number, shown, hole)))
    if listed:
        (workspace / _BEFORE).write_text(listed, encoding='utf-8')
        told.append(_CHECKED)
    (workspace / HOLES).write_text('\n\n'.join(told) + '\n', encoding='utf-8')


def _told(number: int, shown: str, hole: Hole) -> Iterator[str]:
    """What the agent hears of *hole*, whose input or answer is the file *shown*."""
    wrong, why = hole.control.kind == 'must_fail', (hole.control.settled or '').partition(': ')[2]
    yield f'# Hole {number}, {written_out(hole.control.label)}\n'
    if wrong:
        yield f'The verifier gives this answer full marks. A person settled it as wrong: {why}'
    else:
        yield f'The verifier refuses this answer. A person settled it as right: {why}'
    yield from mistake(hole.said)
    if not hole.held_back:
        yield f'The answer itself is `{shown}`.'
    else:
        shows = 'shows it' if not hole.no_proof else 'was meant to show it'
        yield f'`{shown}` is an input that {shows}. It runs at the top of the code.'
        if hole.no_proof:
            yield f'It shows nothing here, so go by the words above: {hole.no_proof}.'
        if hole.shown and not hole.shown.problem:
            yield from printed(hole.shown)
    if not wrong:
        yield f'What it got: {told_run(hole.run)}'


def take(made: Path, gym: Path) -> list[str]:
    """Make *made*, the copy of *gym* that the agent worked on, what *gym* is with its repair: with
    what it changed there, as far as a repair may. Return what it changed besides.

    Raises:
        ValueError: If it left a metadata.json that is none, or one nested too deep to write.
    """
    changed = [rel for rel in _files(made) if _shows(rel) and not _is_same(made / rel, gym / rel)]
    metadata, wanted = _metadata(gym), _metadata(made) if 'metadata.json' in changed else {}
    mended = metadata | {key: wanted[key] for key in _ITS_OWN if key in wanted}
    old, new = _helpers(made, metadata), _helpers(made, mended)

    def counts(rel: str) -> bool:
        if rel.startswith(_STAYS):
            return False
        if rel in _MENDED:
            return True
        if (gym / rel).exists():  # It may not have got it, and then the name is taken.
            return rel in old or _is_same_answer(rel, made, gym)
        # What is in the name of a person is none of the agent's, nor an input for what was there.
        settled = (made / rel).read_bytes().startswith(SETTLED.encode())
        own = is_control(rel) and not settled and not (gym / rel).with_suffix('.diff').exists()
        return rel in new or own

    taken = {rel: (made / rel).read_bytes() for rel in changed if counts(rel)}
    if mended != metadata:
        whole = mended if metadata else {'name': gym.name, **mended}
        try:
            text = json.dumps(whole, indent=2, ensure_ascii=False) + '\n'
        except RecursionError as exc:  # Python 3.12 reads deeper than it writes.
            raise ValueError('metadata.json is nested too deep to write') from exc
        taken['metadata.json'] = text.encode()
    shutil.rmtree(made)
    shutil.copytree(gym, made)
    for rel, data in taken.items():
        (made / rel).parent.mkdir(parents=True, exist_ok=True)
        (made / rel).write_bytes(data)
    besides = {*changed} - {*taken} - {'metadata.json'}
    return sorted(besides) + (['metadata.json'] if wanted and wanted != mended else [])


def _metadata(gym: Path) -> dict:
    """What the metadata.json of *gym* holds. Nothing if there is none, as a gym works without."""
    path = gym / 'metadata.json'
    try:
        metadata = read_json(path.read_text(encoding='utf-8')) if path.is_file() else {}
    except ValueError as exc:
        raise ValueError(f'metadata.json is not valid JSON: {exc}') from exc
    if not isinstance(metadata, dict):
        raise ValueError('metadata.json holds no JSON object')
    return metadata


def _helpers(gym: Path, metadata: dict) -> set[str]:
    """The files of *gym* that *metadata* lists for its verifier."""
    return {rel for _, rel in support_file_paths(gym, listed_support_files(metadata))}


def _is_same(one: Path, other: Path) -> bool:
    return other.is_file() and filecmp.cmp(one, other, shallow=False)


def _is_same_answer(rel: str, made: Path, gym: Path) -> bool:
    """Whether the file *rel* is a control that differs only in what its runs have to say. That can
    hold the number of cases, which a repair changes."""
    if not is_control(rel):
        return False
    texts = ((folder / rel).read_bytes().decode('utf-8', 'replace') for folder in (gym, made))
    (settled, _, answer), (settled_now, expected, answer_now) = map(parts, texts)
    return bool(expected) and (settled, answer) == (settled_now, answer_now)


def _shows(rel: str) -> bool:
    """Whether the file *rel* is no by-product, such as what Python or Claude Code leaves."""
    return not any(part.startswith('.') or part == '__pycache__' for part in rel.split('/'))


def _files(folder: Path) -> list[str]:
    found = (path for path in folder.rglob('*') if path.is_file())
    return sorted(path.relative_to(folder).as_posix() for path in found)
