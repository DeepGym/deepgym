"""Links in the READMEs and the docs point at files that exist, and no word of theirs gets lost."""

import re
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parents[1]
_REPO = _PACKAGE.parent
# README.md at the top of the repo is a symlink to the package's, which is also the PyPI page.
# It is read from both folders, so a relative link in it must exist from both.
_PAGES = [_REPO / 'README.md', _PACKAGE / 'README.md', *sorted((_PACKAGE / 'docs').rglob('*.md'))]
_CHANGELOG = [_PACKAGE / 'CHANGELOG.md', *sorted((_PACKAGE / 'changelog.d').glob('*.md'))]
_FENCED_CODE = re.compile(r'^```.*?^```', re.MULTILINE | re.DOTALL)
_CODE_SPAN = re.compile(r'(`+)(?!`).+?(?<!`)\1(?!`)', re.DOTALL)
_TAG = re.compile(r'<[A-Za-z][\w ./-]*>')
_LINKED_FILE = re.compile(r'\[[^\]]*\]\(([^)\s#]+)')  # ``file`` in ``[text](file#heading)``
_DEFINED_FILE = re.compile(r'^ {0,3}\[[^\]]+\]:\s*<?([^\s>#]+)', re.MULTILINE)  # ``[x]: file``
_OTHER_SITE = re.compile(r'[a-z][a-z0-9+.-]*:')  # https:, mailto:
# The public repo shows a file of this one here. The README links so, since PyPI shows it too.
_ON_GITHUB = re.compile(r'https://github\.com/DeepGym/deepgym/(?:blob|tree)/main/')


def _targets(page: Path) -> list[str]:
    """Every link target of *page* outside its code blocks, inline or reference-style."""
    text = _FENCED_CODE.sub('', page.read_text(encoding='utf-8'))
    return [*_LINKED_FILE.findall(text), *_DEFINED_FILE.findall(text)]


def _missing(page: Path, target: str) -> bool:
    """Whether *target*, linked from *page*, names a file of this repo that is not there."""
    if on_github := _ON_GITHUB.match(target):
        return not (_REPO / target[on_github.end() :]).exists()
    return not _OTHER_SITE.match(target) and not (page.parent / target).exists()


def test_links_point_at_files_that_exist() -> None:
    # ponytail: files only. A stale #heading passes; checking it needs GitHub's slug rule.
    broken = [
        f'{page.relative_to(_REPO)}: {target}'
        for page in _PAGES
        for target in _targets(page)
        if _missing(page, target)
    ]

    assert broken == []


def test_a_placeholder_is_marked_as_code() -> None:
    """Markdown takes a bare ``<path>`` for an HTML tag, so a reader sees nothing in its place."""
    lost = [
        f'{page.relative_to(_REPO)}: {tag}'
        for page in [*_PAGES, *_CHANGELOG]  # The page of a release shows it too.
        for tag in _TAG.findall(
            _CODE_SPAN.sub('', _FENCED_CODE.sub('', page.read_text(encoding='utf-8')))
        )
        if tag not in ('<h1>', '<picture>')  # The README's own HTML.
    ]

    assert lost == []


def test_reference_style_and_github_links_are_read() -> None:
    page = _PACKAGE / 'README.md'

    targets = _targets(page)

    # The README defines its doc links once, as [name]: https://github.com/.../blob/main/...
    assert any(_ON_GITHUB.match(target) and target.endswith('.md') for target in targets)
    assert not _missing(page, 'https://github.com/DeepGym/deepgym/blob/main/LICENSE')
    assert _missing(page, 'https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/gone.md')
    assert not _missing(page, 'https://example.com/elsewhere')
