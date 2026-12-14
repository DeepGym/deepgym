"""The account the console runs as, named in each page so the UI keeps it off the screen.

Text a page shows often holds this account's home folder (an agent's ``pwd``, a traceback)
or its login name (the owner column of ``ls -la``). Each HTML page the console serves names
both in meta tags (see :class:`deepgym.console.security.TokenedStaticFiles`). The UI shows
the home folder as ``~`` and hides the login name, on screen only: its copy buttons copy the
text as it was recorded.
"""

from __future__ import annotations

import os
import re

HOME_META = 'deepgym-home'
USER_META = 'deepgym-user'

SHARED_LOGINS = frozenset({'root', 'user', 'agent'})
"""Logins that many machines share (``agent`` is Harbor's sandbox user), matched in any letter
case, as a page hides a login (``User`` is a common Windows account). None says who someone
is, and each is a word that the UI and ordinary text use."""

# A drive's root, as Windows names it once its separator is stripped: `C:` for `C:\`.
_DRIVE = re.compile(r'[A-Za-z]:')


def account_meta() -> dict[str, str]:
    """Return the meta tags that name this account's home folder and login name.

    The account's own entry is read, not ``$HOME``: a console started with another home still
    shows text that programs wrote in the real one. Without an entry (Windows, or a user id
    some containers run as) both come from the environment variables. A home folder at the
    root of a file system (``/``, or a drive such as ``C:\\``) is left out, and so is a shared
    login (``SHARED_LOGINS``) in any letter case: neither says who someone is, and hiding them
    would rewrite text that only mentions them. A name whose bytes are not UTF-8 is left out
    too, since no page can hold it.

    Returns:
        ``{HOME_META: home, USER_META: login}``, without either one that is not known.
    """
    try:
        import pwd  # not on Windows

        entry = pwd.getpwuid(os.getuid())
        home, user = entry.pw_dir, entry.pw_name
    except (ImportError, KeyError):
        home = os.environ.get('USERPROFILE') or os.environ.get('HOME') or ''
        user = os.environ.get('USERNAME') or os.environ.get('USER') or ''
    home = home.rstrip('/\\')
    meta = {HOME_META: home} if home and not _DRIVE.fullmatch(home) and _utf8(home) else {}
    if user and user.casefold() not in SHARED_LOGINS and _utf8(user):
        meta[USER_META] = user
    return meta


def _utf8(name: str) -> bool:
    """Whether *name* is UTF-8 text: one stored in other bytes reads back with surrogates."""
    try:
        name.encode()
    except UnicodeEncodeError:
        return False
    return True
