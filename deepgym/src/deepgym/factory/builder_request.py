"""The words of the request that a gym is built from, such as those of an issue (``--request``)."""

from __future__ import annotations

import os
import textwrap
from dataclasses import dataclass
from pathlib import Path

from deepgym.qa.evidence import printable

REQUEST_FILE = 'REQUEST.md'
"""The file that holds them: at the top of the workspace for the agent, and in the build's own
folder to start the same build again."""

_PAGE = (
    'https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/'
    'build-with-an-agent.md#the-request'
)


class RequestError(ValueError):
    """What ``--request`` was given holds no words of a request."""


@dataclass(frozen=True)
class Request:
    """The words of a request, and where they come from."""

    words: str
    origin: str
    """As the build names it: the file as the person typed it, a pipe or the command line."""
    file: str | None = None
    """The person's own file by its whole path, if the words come from one."""

    def note(self) -> str:
        """What the build says of it before it starts, so that a wrong file shows."""
        words = self.words.split()
        start = textwrap.shorten(printable(' '.join(words)), 60, placeholder=' ...')
        return f'Request: {len(words)} words from {self.origin}, "{start}"'


def read_request(given: str) -> Request:
    """The request in the file *given*, else in the words *given*.

    Raises:
        RequestError: If there is none.
    """
    try:
        given.encode()
    except UnicodeEncodeError:  # A byte of the command line that is no text.
        raise RequestError('--request holds a byte that is not text in UTF-8.') from None
    path = os.path.expanduser(given)
    if not os.path.exists(path):
        if not given.strip():
            raise RequestError('--request is empty. It has to hold the words of a request.')
        if _names_a_file(given):
            raise RequestError(
                '--request takes a file with the words of a request, or the words themselves. '
                f'{given!r} reads as the name of a file, and there is no such file. DeepGym '
                f'fetches no issue. Write the words into a file first, that always works: {_PAGE}'
            )
        return Request(given, 'the command line')
    if os.path.isdir(path):
        raise RequestError(f'--request {given} is a folder. It takes a file with the words.')
    try:
        words = Path(path).read_bytes().decode('utf-8')
    except UnicodeDecodeError:
        raise RequestError(f'--request {given} is not a text file in UTF-8.') from None
    except OSError as exc:
        raise RequestError(f'--request {given} cannot be read: {exc.strerror}.') from exc
    if not words.strip():
        raise RequestError(f'--request {given} is empty. It has to hold the words of a request.')
    if os.path.isfile(path):
        return Request(words, given, os.path.abspath(path))
    return Request(words, 'a pipe')  # As of the shell's <(gh issue view ...).


def _names_a_file(given: str) -> bool:
    """Whether *given* reads as a file's name or an issue's address and not as a request: it is
    one word, or one line that ends as the name of a text file does."""
    named = '\n' not in given and given.lower().endswith(('.md', '.txt'))
    return named or len(given.split()) == 1
