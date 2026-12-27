"""The files under ``repo/`` of a gym: read from a commit of its source for ``deepgym new`` to copy,
and compared with that commit by the gate of a build."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from deepgym.factory.builder_git import read_git
from deepgym.models import stays_inside
from deepgym.qa.report import SOURCE_CHECK, QACheck

_COMMIT = re.compile(r'\b[0-9a-f]{7,64}\b(?:[~^]\d*)*')
"""How a note names a commit: by its id, or as ``FIX^`` or ``FIX~3``, by one that comes later."""
_GIT_FOLDER = re.compile(r'\.git|git~\d', re.IGNORECASE)
_UNSEEN = re.compile('[\u200c-\u200f\u202a-\u202e\u206a-\u206f\ufeff]')
"""What a Mac's disk leaves out of a name, so that git refuses it in a spelling of ``.git``."""
_LFS = b'version https://git-lfs.github.com/spec/'
"""How the text begins that Git LFS keeps in place of a file."""


@dataclass(frozen=True)
class CommitFiles:
    """Files of one commit."""

    commit: str
    """Its whole id."""
    files: dict[str, bytes]
    """The text files by their path in the repository, in the order in which they were asked for."""
    left_out: tuple[str, ...]
    """What a gym cannot hold: links, and files that are no UTF-8 text, or whose name is none, or
    that lie in Git LFS."""


def commit_files(repo: Path, revision: str, paths: Sequence[str]) -> CommitFiles:
    """Read *paths*, each a file or a folder of *repo*, or ``.`` for all of it, as they are in the
    commit *revision*.

    Raises:
        ValueError: If *revision* names no commit of *repo*, or one of *paths* is not in it, holds a
            path that git would not check out or two that many a disk takes for one, or has no text
            at all.
    """
    if '' in paths:
        raise ValueError('--files has an empty path. For the whole repository, give a dot')
    try:
        commit = _commit(repo, revision)
    except ValueError as exc:
        raise ValueError(f'{revision!r} names no commit of {repo}: {exc}') from exc
    asked = [PurePosixPath(path).as_posix() for path in paths]
    found = _tree(repo, commit, asked)
    below = {path: [name for name in found if _is_below(name, path)] for path in asked}
    if absent := [path for path in asked if not below[path]]:
        raise ValueError(
            f'Not in commit {commit[:12]}: {", ".join(absent)}. Paths start at the top of the '
            'repository'
        )
    if refused := [name for name in found if not _checks_out(name)]:
        raise ValueError(f'Commit {commit[:12]} holds what git does not check out: {refused[0]!r}')
    tree = {name: found[name] for names in below.values() for name in names}
    contents = _contents(repo, [blob for blob in tree.values() if blob])
    files = {
        name: contents[blob]
        for name, blob in tree.items()
        if blob and _text(contents[blob]) and '\ufffd' not in name
    }
    left_out = tuple(name for name in tree if name not in files)
    if not files:
        raise ValueError(
            f'A gym can hold only text files, and none of these is one: {", ".join(left_out)}'
        )
    alike = defaultdict(list)
    for name in files:
        alike[unicodedata.normalize('NFC', name).casefold()].append(name)
    if several := [names for names in alike.values() if len(names) > 1]:
        both = ' and '.join(map(repr, several[0]))
        raise ValueError(f'A gym cannot hold {both}: many a disk takes them for one')
    return CommitFiles(commit, files, left_out)


def source_check(repo: Path | None, gym: Path, note: Path) -> QACheck | None:
    """Compare each file under ``repo/`` of *gym* with the commit that *note* names, for a person to
    see which ones the agent wrote or cut down. None if *gym* has no such file.

    Args:
        repo: The Git repository that the gym was built from, or None if there is none here.
        gym: The gym's folder.
        note: Its ``SOURCE.md``. It may name several commits, or only the fix: of them and the
            ones before them, the one with the most equal files counts.
    """
    root = gym / 'repo'
    files = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob('*'))
        if path.is_file()
    }
    if not files:
        return None
    if repo is None:
        details = 'the source is no Git repository on this machine to compare repo/ with'
        return QACheck(name=SOURCE_CHECK, status='skip', details=details)
    try:
        trees = {commit: _tree(repo, commit) for commit in _named(repo, note)}
        if not trees:
            raise ValueError('SOURCE.md names no commit of the source')
        details = _compared(repo, trees, files) + _of_the_grader(gym, files, trees)
    except ValueError as exc:
        details = f'repo/ could not be compared with the source: {exc}'
        return QACheck(name=SOURCE_CHECK, status='skip', details=details)
    return QACheck(name=SOURCE_CHECK, status='pass', details=details)


def _compared(repo: Path, trees: dict[str, dict[str, str]], files: dict[str, bytes]) -> str:
    """How many of *files* are those of the commit, and how the others differ. Of several commits,
    by their *trees*, the one that has the most of them counts."""
    equal = {
        commit: [name for name, data in files.items() if _blob(data, commit) in _found(tree, name)]
        for commit, tree in trees.items()
    }
    commit = max(trees, key=lambda commit: len(equal[commit]))
    said = (
        f'{len(equal[commit])} of {len(files)} files under repo/ are those of commit '
        f'{commit[:12]}, byte for byte'
    )
    others = [name for name in files if name not in equal[commit]]
    tree = trees[commit]
    differ = [f'{name} ({_difference(repo, tree, name, files[name])})' for name in others]
    return f'{said}. The others: {", ".join(differ)}' if differ else said


def _of_the_grader(gym: Path, files: Iterable[str], trees: dict[str, dict[str, str]]) -> str:
    """A sentence about those of *files* that no commit of *trees* has and that the gym's verifier
    names by itself, as the one that it starts, and not only in a list of files. '' if there are
    none."""
    try:
        code = ast.parse((gym / 'verifier.py').read_bytes())
    except (OSError, SyntaxError, ValueError):
        return ''
    listed = {
        id(item)
        for node in ast.walk(code)
        if isinstance(node, (ast.Tuple, ast.List, ast.Set))
        for item in node.elts
    }
    alone = {
        node.value
        for node in ast.walk(code)
        if isinstance(node, ast.Constant) and id(node) not in listed
    }
    own = [n for n in files if n in alone and not any(_found(tree, n) for tree in trees.values())]
    if not own:
        return ''
    return (
        f'. verifier.py itself uses {", ".join(own)}: a piece of the grader belongs beside repo/, '
        'and not in it'
    )


def _difference(repo: Path, tree: dict[str, str], name: str, data: bytes) -> str:
    """How the file *name* of a gym, with *data*, differs from the one in *tree*."""
    found = _found(tree, name)
    if not found:
        return 'not in that commit'
    if len(found) > 1:
        return f'none of the {len(found)} files of that name there'
    (blob,) = found
    mine, theirs = Counter(data.splitlines()), Counter(_contents(repo, [blob])[blob].splitlines())
    added, gone = (mine - theirs).total(), (theirs - mine).total()
    if not added and not gone:
        return 'other line ends, or the same lines in another order'
    return f'{added} line{"s" if added != 1 else ""} added, {gone} left out'


def _named(repo: Path, note: Path) -> list[str]:
    """The commits of *repo* that the text of *note* names, in its order, and then the one before
    each, as a note may name the fix alone."""
    try:
        text = note.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return []
    found: dict[str, None] = {}
    for name in dict.fromkeys(_COMMIT.findall(text)):
        try:
            found[_commit(repo, name)] = None
        except ValueError:
            continue  # Another hexadecimal word, such as the id of a file.
    for commit in list(found):
        with contextlib.suppress(ValueError):  # Nothing is before the first commit.
            found[_commit(repo, f'{commit}^')] = None
    return list(found)


def _commit(repo: Path, revision: str) -> str:
    """The whole id of the commit that *revision* names in *repo*."""
    if revision.startswith('-'):
        raise ValueError('it begins with a dash')  # Git would read it as an option.
    return read_git(repo, 'rev-parse', '--verify', f'{revision}^{{commit}}').decode().strip()


def _tree(repo: Path, commit: str, paths: Sequence[str] = ()) -> dict[str, str]:
    """The blob of each file of *commit* at or below *paths*, or of all, by its path, with a
    U+FFFD for what is no UTF-8. A link and a submodule have ''."""
    listed = read_git(repo, 'ls-tree', '-r', '-z', '--full-tree', commit, '--', *paths)
    rows = [row.partition('\t') for row in listed.decode('utf-8', 'replace').split('\0') if row]
    return {path: entry.split()[2] if entry.startswith('100') else '' for entry, _, path in rows}


def _contents(repo: Path, blobs: Iterable[str]) -> dict[str, bytes]:
    """The bytes of each of *blobs*."""
    wanted = list(dict.fromkeys(blobs))
    said = read_git(repo, 'cat-file', '--batch', stdin='\n'.join(wanted).encode())
    contents, at = {}, 0
    for blob in wanted:
        start = said.index(b'\n', at) + 1
        head = said[at:start].split()
        if head[-1] == b'missing':
            raise ValueError(
                f'{repo} does not hold every file of that commit. Is it a partial clone?'
            )
        end = start + int(head[2])
        contents[blob], at = said[start:end], end + 1
    return contents


def _found(tree: dict[str, str], name: str) -> list[str]:
    """The blobs in *tree* that the file *name* of a gym may be: the one with that path, or else
    each whose first folders the gym may have dropped."""
    return [tree[name]] if name in tree else [tree[p] for p in tree if p.endswith(f'/{name}')]


def _blob(data: bytes, commit: str) -> str:
    """The id that Git gives a file with *data* in the repository of *commit*."""
    digest = hashlib.sha1 if len(commit) == 40 else hashlib.sha256
    return digest(b'blob %d\0' % len(data) + data).hexdigest()


def _is_below(name: str, path: str) -> bool:
    """Whether *name* is the file *path*, or in that folder. ``.`` is the whole repository."""
    return path in ('.', name) or name.startswith(f'{path}/')


def _checks_out(name: str) -> bool:
    """Whether git would write *name* on a checkout. It refuses a path that leads out of the folder
    or into its own ``.git``, in any spelling that a disk takes for it. A commit made by hand can
    hold one."""
    parts = (_UNSEEN.sub('', part).rstrip(' .') for part in name.split('/'))
    return stays_inside(name) and not any(_GIT_FOLDER.fullmatch(part) for part in parts)


def _text(data: bytes) -> bool:
    """Whether a gym can hold *data*: it reads its files as UTF-8 text. What Git LFS keeps in place
    of a file is not that file."""
    try:
        data.decode('utf-8')
    except UnicodeDecodeError:
        return False
    return not data.startswith(_LFS)
