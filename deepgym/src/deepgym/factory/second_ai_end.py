"""What the session of a second AI leaves: its answers, signed with its model, and its last words.
The session for a patch gym runs on this machine (:mod:`deepgym.factory.second_ai`), and the one for
a Harbor task at E2B (:mod:`deepgym.factory.second_ai_harbor`).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from pydantic import JsonValue

from deepgym.exceptions import ProviderUnavailableError
from deepgym.factory.builder_session import own_error
from deepgym.json_reading import read_json
from deepgym.qa.answer_files import WORDS, answers_in
from deepgym.qa.evidence import printable, quoted, shown
from deepgym.redaction import Scrub

ANSWERS = 'claude'
"""The folder with its answers, by which QA names each of them."""
RECORD = 'session.jsonl'
"""The file that keeps what the session did, beside its answers."""
SAID = 'said.txt'
"""The file with its last words, for a person: what it did not try, and what in the task and the fix
does not fit."""


class Written(NamedTuple):
    """What a session has left."""

    answers: Path
    """The folder with its answers."""
    after: list[str]
    """What to say of it once QA has graded them."""


def read_end(
    events: Sequence[Mapping[str, JsonValue]], ended: str, scrub: Scrub, place: Path
) -> tuple[str, str]:
    """The model of a session, by its *events*, and why it ended if that was an error: in its own
    words, or else *ended*. Without an error its last words go into *place*."""
    error = shown(own_error(events), scrub) or ended
    if last := '' if error else shown(_last_words(events), scrub):
        (place / SAID).write_text(f'{last}\n', encoding='utf-8')
    return model_of(events), error


def hand_over(
    place: Path, suffix: str, sign: Mapping[str, str], error: str, say: Callable[[str], None]
) -> Written:
    """The answers that a session has left in *place*, a file with *suffix* for each. *sign* is what
    to note of every one, such as its model. *error* is why it ended if that was an error, and what
    to do then.

    Raises:
        ProviderUnavailableError: If it left none.
    """
    answers = place / ANSWERS
    names = [path.stem for path in answers_in(answers, suffix)]
    why = error or 'It gave no reason.'
    if not names:
        raise ProviderUnavailableError(f'The second AI ended without an answer. {why}')
    if error:
        say(f'The second AI ended early, so some of its answers can be missing. {why}')
    _sign(answers / WORDS, names, sign)
    if not (said := place / SAID).is_file():
        return Written(answers, [])
    first = 'Read first what the second AI says of its answers and of the gym'
    words = quoted(said.read_text(encoding='utf-8'))
    return Written(answers, [f'\n{first} ({said}):\n\n{words}\n'])


def model_of(events: Sequence[Mapping[str, JsonValue]]) -> str:
    """The name of the model, which Claude Code's first event has, or nothing."""
    named = (event.get('model') for event in events if event.get('subtype') == 'init')
    return next((printable(name) for name in named if isinstance(name, str)), '')


def _last_words(events: Sequence[Mapping[str, JsonValue]]) -> str:
    last = [event.get('result') for event in events if event.get('type') == 'result']
    return str(last[-1] or '').expandtabs(4) if last else ''


def _sign(words: Path, names: list[str], sign: Mapping[str, str]) -> None:
    """Note *sign* in *words* for each of the answers *names*. What the session says of them stays,
    as text that UTF-8 can hold, unless it is no JSON object of objects."""
    try:
        held = read_json(words.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        held = {}
    said = held if isinstance(held, dict) else {}
    signed = {}
    for name in names:
        told = said[name] if isinstance(said.get(name), dict) else {}
        texts = {k: v if isinstance(v, str) else json.dumps(v) for k, v in told.items()}
        fit = {k: v.encode('utf-8', 'backslashreplace').decode() for k, v in texts.items()}
        signed[name] = fit | sign
    words.write_text(json.dumps(signed, indent=2) + '\n', encoding='utf-8')
