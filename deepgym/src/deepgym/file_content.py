"""The content of an environment's starting file: text, or bytes for a file that is not."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Annotated

from pydantic import BeforeValidator, PlainSerializer, WithJsonSchema


def _file_bytes(content: object) -> object:
    """A local file's ``Path`` read in, and the JSON form of bytes decoded; else *content*.

    Raises:
        ValueError: If ``{"base64": ...}`` holds anything but base64 text.
    """
    if isinstance(content, Path):
        return content.read_bytes()
    if isinstance(content, dict) and content.keys() == {'base64'}:
        encoded = content['base64']
        if not isinstance(encoded, str):
            raise ValueError('"base64" must hold base64 text')
        return base64.b64decode(encoded, validate=True)
    return content


def _tagged_base64(content: bytes) -> dict[str, str]:
    """Bytes in JSON as ``{"base64": ...}``, which no text file serializes as."""
    return {'base64': base64.b64encode(content).decode('ascii')}


FileContent = (
    str
    | Annotated[
        bytes,
        BeforeValidator(_file_bytes),
        PlainSerializer(_tagged_base64, when_used='json'),
        WithJsonSchema(
            {
                'type': 'object',
                'properties': {'base64': {'type': 'string', 'contentEncoding': 'base64'}},
                'required': ['base64'],
                'additionalProperties': False,
            }
        ),
    ]
)
"""A starting file's content: text, or bytes for a file that is not text, given as bytes,
as a local file's ``Path``, or in JSON as ``{"base64": ...}``. A ``Path`` is read when the
environment is made, a relative one from the folder the process runs in (the shell's), so
an environment file names its neighbours as ``Path(__file__).with_name('data.db')``."""
