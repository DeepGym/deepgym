"""The host relay's part of a poll of a CLI run (see :mod:`deepgym.cli_relay`): the Python that
runs in the sandbox after the poll, in the same process, and the line of JSON it prints."""

from __future__ import annotations

from pydantic import BaseModel

# Run twice, it does the same, so a poll the sandbox provider lost can be sent again. It deletes
# what is left of the requests the host is done with, and the files of those it read. It claims
# waiting requests in order while the host has room for their number and bytes, a request taken
# that the host holds no exchange for among them: a poll whose answer the host never got claimed
# it. It passes up to 64 KiB of refusal records (the rest on later polls), which the host deletes
# once it has them. It names the requests whose CLI hung up (.gone), which it never claims, and
# those the sandbox could not hold (.failed), and whether a request had to wait for room.
_PART = """
import json, sys
from contextlib import suppress
from pathlib import Path


def _relay_poll(folder, room, budget, swept, read, held):
    answer = {'claimed': [], 'refused': [], 'gone': [], 'failed': [], 'full': False}
    if not folder.is_dir():
        return answer
    number = lambda path: path.name.split('.')[0]
    in_order = lambda paths: sorted(paths, key=lambda path: int(number(path)))
    over = [path for path in folder.iterdir() if number(path) in swept]
    for path in [*over, *(folder / f'{name}.taken' for name in read)]:
        with suppress(FileNotFoundError):  # missing_ok, which Python has since 3.8
            kept = path.resolve()
            path.unlink()
            kept.unlink()  # the request itself, if the disk had room for it
    answer['gone'] = [number(path) for path in folder.glob('*.gone')]
    lost = [path for path in folder.glob('*.taken') if number(path) not in held]
    size = 0
    for path in in_order([*lost, *folder.glob('*.request')]):
        if number(path) in answer['gone']:
            continue
        length = path.stat().st_size
        if len(answer['claimed']) == room or size + length > budget:
            answer['full'] = True
            break
        if path.suffix == '.request':
            path.rename(path.with_suffix('.taken'))
        answer['claimed'].append([number(path), length])
        size += length
    spent = 0
    for path in in_order(folder.glob('*.refused')):
        record = path.read_text()
        if answer['refused'] and spent + len(record) > 65536:
            break
        answer['refused'].append([number(path), record])
        spent += len(record)
    answer['failed'] = [number(path) for path in folder.glob('*.failed')]
    return answer
"""


class _Answer(BaseModel):
    """What the relay's part of a poll prints (:data:`_PART`)."""

    claimed: list[tuple[str, int]]
    refused: list[tuple[str, str]]
    gone: list[str]
    failed: list[str]
    full: bool


def polling(room: int, budget: int, swept: list[str], read: list[str], held: list[str]) -> str:
    """The relay's part of a poll, on the run's folder (its first argument), for *room* more
    requests of *budget* bytes. It deletes what is left of the requests numbered *swept* and
    the files of those numbered *read*, and claims again a request taken that *held*, the
    host's exchanges, does not name."""
    arguments = ', '.join(map(repr, (room, budget, swept, read, held)))
    return f"{_PART}\nprint(json.dumps(_relay_poll(Path(sys.argv[1]) / 'relay', {arguments})))\n"


def read_answer(line: str) -> dict:
    """Read the line the relay's part of a poll printed (see :func:`polling`).

    Raises:
        ValueError: If it is not of that part's shape.
    """
    return _Answer.model_validate_json(line).model_dump(mode='json')
