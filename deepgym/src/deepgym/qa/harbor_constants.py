"""Construct constant answer scripts from the shape of a Harbor reference's JSON output."""

from __future__ import annotations

import gzip
import io
import json
import re
import shlex
import tarfile
from decimal import Decimal
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from deepgym.session import _MAX_ARCHIVE_BYTES

if TYPE_CHECKING:
    from deepgym.harbor.agent import AgentRun
    from deepgym.harbor.task import HarborTask

CONSTANT_KINDS = ('empty_list', 'all_true', 'all_false', 'empty_file')

# Older task folders can explicitly tell the agent to write an answer.json without artifacts.
_LEGACY_ANSWER = re.compile(
    r'\b(?:write|save|submit|produce)\b[^\n;!?]*?'
    r'(?<![\w./-])(/?(?:[\w.-]+/)*answer\.json)(?![\w/-]|\.\w)',
    re.IGNORECASE,
)


def json_outputs(task: HarborTask) -> tuple[str, ...]:
    """Identify declared JSON artifacts, or a legacy named answer file."""
    if task.artifacts is not None:
        return tuple(
            a.source
            for a in task.artifacts
            if any(
                PurePosixPath(name).suffix.lower() == '.json'
                for name in (a.source, a.destination)
                if name
            )
        )
    return tuple(dict.fromkeys(_LEGACY_ANSWER.findall(task.instruction)))


def _constant(value: object, boolean: bool | None) -> object:
    """Keep JSON keys and scalar types. None empties every array."""
    if isinstance(value, dict):
        return {key: _constant(item, boolean) for key, item in value.items()}
    if isinstance(value, list):
        return [] if boolean is None else [_constant(item, boolean) for item in value]
    if isinstance(value, bool):
        return bool(boolean)
    if isinstance(value, str):
        return ''
    return None if value is None else 0


def _has_list(value: object) -> bool:
    return isinstance(value, list) or (
        isinstance(value, dict) and any(_has_list(item) for item in value.values())
    )


def _finite_json(token: str) -> None:
    raise ValueError(f'invalid JSON constant {token}')


def _distinct_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate key in reference JSON')
    return result


def constant_scripts(task: HarborTask, run: AgentRun, paths: tuple[str, ...]) -> dict[str, str]:
    """Build submissions differing from the reference in at least one JSON artifact.

    Read only regular members in memory. The transfer budget also bounds the expanded tar
    while QA inspects it on the host; an unreadable archive makes the check inconclusive.
    """
    workdir = PurePosixPath(run.workdir)
    archive_root = (
        PurePosixPath('/') if task.resolved_artifacts(run.workdir) is not None else workdir
    )
    members: dict[PurePosixPath, PurePosixPath] = {}
    for name in paths:
        path = workdir / name
        if '..' in path.parts or not path.is_relative_to(archive_root):
            raise ValueError(f'JSON answer path is outside the transferred workspace: {name!r}')
        members[path.relative_to(archive_root)] = PurePosixPath(name)
    with gzip.GzipFile(fileobj=io.BytesIO(run.workspace)) as packed:
        raw = packed.read(_MAX_ARCHIVE_BYTES + 1)
    if len(raw) > _MAX_ARCHIVE_BYTES:
        raise ValueError(f'expanded reference archive exceeds the {_MAX_ARCHIVE_BYTES} byte budget')
    scripts = {kind: ['set -eu'] for kind in CONSTANT_KINDS}
    different: set[str] = set()
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:') as archive:
        seen = set()
        for member in archive:
            key = PurePosixPath(member.name)
            if key not in members:
                continue
            if key in seen or not member.isreg() or member.issparse():
                raise ValueError(f'ambiguous or non-regular reference JSON artifact: {key}')
            seen.add(key)
            answer = b''
            if member.size:
                different.add('empty_file')
                with archive.extractfile(member) as stream:
                    answer = json.load(
                        stream,
                        parse_float=Decimal,
                        parse_constant=_finite_json,
                        object_pairs_hook=_distinct_keys,
                    )
            target = shlex.quote(str(members[key]))
            for kind, lines in scripts.items():
                lines.append(f'mkdir -p -- {shlex.quote(str(members[key].parent))}')
                if kind == 'empty_file':
                    lines.append(f': > {target}')
                    continue
                boolean = None if kind == 'empty_list' else kind == 'all_true'
                if not member.size:
                    value = [] if boolean is None else boolean
                elif boolean is None and not _has_list(answer):
                    value = []
                else:
                    value = _constant(answer, boolean)
                if value != answer:
                    different.add(kind)
                constant = json.dumps(value, separators=(',', ':'))
                lines.append(f'printf %s {shlex.quote(constant)} > {target}')
    if missing := members.keys() - seen:
        raise ValueError(
            f'reference produced no JSON artifact at {", ".join(map(str, sorted(missing)))}'
        )
    return {kind: '\n'.join(lines) + '\n' for kind, lines in scripts.items() if kind in different}
