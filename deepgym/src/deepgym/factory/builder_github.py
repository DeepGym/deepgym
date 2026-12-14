"""The GitHub repository a build's source is in, and the pages Claude Code reads for it."""

from __future__ import annotations

import re
from urllib.parse import urlsplit

# GitHub serves a repository's files one by one from this host. The request and fix a gym is
# built from are on the repository's github.com pages.
_FILES = 'raw.githubusercontent.com'
_OWNER = re.compile(r'[A-Za-z0-9-]+')
_REPO = re.compile(r'(?!\.\.?$)[A-Za-z0-9._-]+')


def github_repository(source: str) -> str | None:
    """The github.com address of the GitHub repository a *source* URL is in, or None."""
    url = urlsplit(source)
    owner, _, rest = url.path.removeprefix('/').partition('/')
    repo = rest.partition('/')[0].removesuffix('.git')
    if url.hostname not in {'github.com', _FILES}:
        return None
    if _OWNER.fullmatch(owner) and _REPO.fullmatch(repo):
        return f'https://github.com/{owner}/{repo}'
    return None


def pages_only(source: str) -> list[str]:
    """The hosts Claude Code's WebFetch may read and its shell may not: github.com for a file
    on raw.githubusercontent.com, whose request and fix are on the repository's pages there."""
    if urlsplit(source).hostname == _FILES and github_repository(source):
        return ['github.com']
    return []
