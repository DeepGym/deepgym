"""Take the folders of the computer QA ran on out of a text that other people get to read."""

from __future__ import annotations

import contextlib
import os
import re
from collections.abc import Iterable
from pathlib import Path

_ENDS = r"""\s\x1b'"`,;:()<>\[\]"""  # what ends a path without quotes
# Folders that are the same everywhere: a sandbox's, with the gym's own files in them, the
# system's, and an address of the web without its host. None is somebody's.
_EVERYWHERE = (
    r'(?:app|code|logs|output|repo|root|solution|testbed|tests|usr/src/app|workspace'
    r'|home/(?:agent|dgagent|user)|opt/deepgym[\w-]*|tmp/deepgym'
    r'|bin|dev|etc|lib\w*|proc|sbin|usr/(?:local/)?(?:bin|include|lib\w*|sbin|share)'
    r'|api|rest|v\d+)(?![\w.-])'
)
# How a path of a computer starts. A file of the gym (`repo/x.py`), an address of the web, a
# fraction (6/6) and a date start otherwise, and a path of one name, `/tmp`, is nobody's folder.
_START = (
    r'(?:[A-Za-z][\w+.-]{0,20}:/{3,}|file:[/\\]+'  # file:///Users/..., sqlite:////Users/...
    r'|~(?:[A-Za-z_][\w.-]*)?/'  # ~/x, ~jane/x
    r'|(?:\.\./)+(?:Users|home|private|root|tmp|var)/'  # as pytest names a folder far away
    rf'|\\?/(?!{_EVERYWHERE})(?=[\w.][^{_ENDS}/]*/))'  # /home/..., and \/home\/... in some JSON
)
_WINDOWS = (
    r'(?:~\\|[A-Za-z]:[/\\]+(?![/\\]|deepgym\b)'  # C:\Users\..., but C:\deepgym is a sandbox's
    # \\server\share, as it stands and with each backslash doubled. \\bword\\b is a pattern.
    r'|\\\\(?!\\)[\w.$?-]{2,}\\(?!\\)|\\{4}(?!\\)[\w.$?-]{2,}\\\\(?!\\))'
)
# Not in the middle of a word or of a longer path, nor after what stands for a part of one, as in
# {id}/files/x and repo/**/x/y, nor in a request, GET /orders/7/items. But after an option
# (-I/home/...), and after a line's end or a colour, also as repr and JSON write them.
_BEFORE = (
    r'(?:(?<![\w.~/\\)\]}])(?<!/\*)(?<!/\*\*)'
    r'(?<!GET )(?<!PUT )(?<!HEAD )(?<!POST )(?<!PATCH )(?<!DELETE )'
    r'|(?<=(?<![\w-])-[A-Za-z])|(?<=\\[nrt])'
    r'|(?P<colour>(?:\x1b|\\x1b|\\u001b)\[[\d;]*[mK]))'
)
_SLASH = r'(?:\\{0,4}/|%2[Ff]){1,4}'  # as it is, doubled, escaped, or in an address


def _in_quotes_or_not(
    start: str, before: str = _BEFORE, on: str = r'(?!\\(?:[nrt]|x1b|u001b))'
) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """What finds a path that begins with *start*, in quotes and without. It goes on where *on*
    lets it: not over a line's end or a colour that repr wrote. On Windows a name can begin so."""
    return (
        re.compile(rf"""(?P<quote>['"`]){start}(?:(?!(?P=quote)){on}[^\n])*(?P=quote)"""),
        re.compile(rf'{before}{start}(?:\\\ |{on}[^{_ENDS}])*'),
    )


_ANY = (_in_quotes_or_not(_WINDOWS, on=''), _in_quotes_or_not(_START))


def _known(folder: Path) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """What finds *folder* itself, however it is written. No other text has two such names in a
    row, so then it goes whatever stands before it, and a home without its first slash too, as
    tar writes it. One of a single name can be a part of a file of the gym, `repo/app/x.py`."""
    names = [re.escape(name).replace(r'\ ', r'(?:\\?\ |%20)') for name in folder.parts[1:]]
    written = _SLASH.join(names) + r'(?![\w-])'
    if len(names) == 1:
        return _in_quotes_or_not(_SLASH + written)
    slash = f'(?:{_SLASH})?' if names[0] in ('Users', 'home') else _SLASH
    return _in_quotes_or_not(slash + written, before=r'(?P<colour>)')


def folders_of_this_run(gym: Path) -> list[Path]:
    """The folder of *gym*, the one this process was started in and the home folder. The last two
    can be missing: a folder can be deleted meanwhile, and a container's user can have no home."""
    folders = [gym.resolve()]
    for where in (Path.cwd, Path.home):
        with contextlib.suppress(OSError, RuntimeError):
            folders.append(where())
    return folders


def without_local_paths(text: str, folders: Iterable[Path] = ()) -> str:
    """*text* with ``...`` in place of each path of a computer, as far as its spelling tells one.
    *folders* are known, and those above them that have two names or more: they go in every
    spelling and wherever they lie, blanks and all."""
    given = set(folders)
    above = {each for folder in given for each in folder.parents if len(each.parts) > 2}
    longest_first = sorted(given | above, key=lambda folder: len(os.fspath(folder)), reverse=True)
    there = (folder for folder in longest_first if folder.parts[1:] and folder.parts[1] in text)
    for quoted, bare in (*map(_known, there), *_ANY):
        text = bare.sub(r'\g<colour>...', quoted.sub(r'\g<quote>...\g<quote>', text))
    return text
