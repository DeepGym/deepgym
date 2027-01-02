"""Approval records: the evidence that an environment folder passed QA as it is now.

``deepgym qa <folder> --approve --by NAME`` writes ``approval.json`` once, read-only:
the full QA report, a sha256 of every file in the folder, the deepgym version and
the time. ``deepgym check`` recomputes the hashes and flags an approval that no
longer matches, so a delivered env pack carries proof of exactly what was tested.

The advisory verifier lint's warnings ride along under ``lint``, marked advisory:
they inform the reader and are never evidence that the verifier isolates the solution.
"""

from __future__ import annotations

import contextlib
import os
import re
import shlex
import shutil
import stat
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from deepgym import __version__
from deepgym.case_text import some
from deepgym.cli_mode import where_for_qa
from deepgym.exceptions import DeepGymError
from deepgym.file_hashing import changes, file_sha256
from deepgym.file_writing import write_atomically
from deepgym.json_reading import read_json
from deepgym.json_walk import map_json
from deepgym.judge import local_runs_root
from deepgym.models import is_control
from deepgym.qa.local_paths import folders_of_this_run, without_local_paths
from deepgym.qa.report import (
    DIFFICULTY_CHECK,
    MUTANTS_CHECK,
    QA_RULES_VERSION,
    QACheck,
    QAReport,
)
from deepgym.registry import (
    IGNORED_NAMES,
    listed_support_files,
    load_environment_dir,
    support_file_paths,
)
from deepgym.solution_runtime import _patched
from deepgym.verifier_lint import ADVISORY_NOTE

APPROVAL_FILE = 'approval.json'
FROZEN_FILE = 'frozen.sha256'
"""The list of ``deepgym freeze``. It holds the approval too, so no approval counts it."""

_REQUIRED = ('reference_passes', 'deterministic')
"""Checks every approval needs passed: a working reference that scores the same each run."""

_ASKED_FOR = (MUTANTS_CHECK, DIFFICULTY_CHECK)
"""Checks a report holds only when asked for (--mutants, --model); then they must pass too."""


class LintRecord(BaseModel):
    """The advisory verifier lint's warnings, kept for the reader; never safety evidence."""

    model_config = ConfigDict(frozen=True)

    advisory: Literal[True] = True
    note: str = ADVISORY_NOTE
    warnings: list[str]


class Approval(BaseModel):
    """What approval.json holds. Provenance has no defaults, so a record read back never
    gains a time, version or lint result it didn't store."""

    model_config = ConfigDict(frozen=True)

    environment: str
    approved_by: str = Field(min_length=1)
    approved_at: datetime
    deepgym_version: str
    hashes: dict[str, str]
    """Everything the env is made of, by relative POSIX path: '<sha256> <octal mode>'
    for a file, 'directory <octal mode>' for a directory, 'symlink to <target>'."""
    report: QAReport
    lint: LintRecord

    @field_validator('report', mode='before')
    @classmethod
    def _report_keeps_its_time(cls, value: object) -> object:
        """Refuse a stored report without created_at rather than date it now."""
        if isinstance(value, dict) and 'created_at' not in value:
            raise ValueError('the QA report has no created_at')
        return value


def _support_files(env_dir: Path) -> list[str]:
    """The support_files metadata.json lists, or none if it can't be read."""
    try:
        return listed_support_files(
            read_json((env_dir / 'metadata.json').read_text(encoding='utf-8'))
        )
    except (OSError, ValueError):
        return []


def missing_evidence(report: QAReport) -> list[str]:
    """Return the checks an approval of *report* needs that didn't pass.

    That is reference_passes and deterministic, plus mutants_killed and difficulty when
    the report has them (they were asked for): a skipped one approves nothing.
    """
    status = {check.name: check.status for check in report.checks}
    needed = [*_REQUIRED, *(name for name in _ASKED_FOR if name in status)]
    return [name for name in needed if status.get(name) != 'pass']


def _rules_problem(found: int | None, rerun: str) -> str | None:
    """Say why a QA report under rules version *found* is no evidence for this build.

    Args:
        found: The QA rules version the report carries, or None if it carries none.
        rerun: What to do about a report older than this build's rules.

    Returns:
        A message naming both versions and what to do, or None when they are the same.
    """
    if found == QA_RULES_VERSION:
        return None
    made = (
        'has no QA rules version' if found is None else f'was made under QA rules version {found}'
    )
    if found is not None and found > QA_RULES_VERSION:
        return (
            f'it {made}, but this build of deepgym only knows version {QA_RULES_VERSION}: '
            'this build is older, so upgrade deepgym'
        )
    return (
        f'stale QA rules: it {made}, and this build of deepgym uses version '
        f'{QA_RULES_VERSION}; {rerun}'
    )


_READS_WHOLE = (0, 8, 20)
"""The first version of deepgym that reads a patch whole if a hunk's header counts its lines wrong
or a blank line stands before a hunk. One before it left out what follows, or refused the patch."""

_REFUSED_BEFORE_TOO = (
    'files is not supported',
    'renaming is not supported',
    'which is not one of ',
    'no unified diff found ',
    'no hunk follows the file header',
)
"""What the reader says of a patch that the versions before it refused for the same reason."""


def _reading_problem(env_dir: Path, version: str, rerun: str) -> str | None:
    """Say why a QA report by deepgym *version* is no evidence for the patches in *env_dir*, its
    reference and its controls: that version may have read one otherwise than this one does. It
    did not if this one has no remark on the patch, or refuses it for an old reason.

    Args:
        env_dir: The environment folder.
        version: The deepgym version that made the report.
        rerun: What to do about it.

    Returns:
        A message naming each such patch, its hunk and what to do, or None if there is none.
    """
    if tuple(map(int, re.findall(r'\d+', version)[:3])) >= _READS_WHOLE:
        return None
    patches = [env_dir / 'reference_solution.diff', *sorted(env_dir.glob('controls/must_*/*.diff'))]
    try:
        env = load_environment_dir(env_dir)
        files = getattr(env, 'patch_files', {})
        judge = [getattr(env, 'verifier_source', ''), *files.values()]
        if not any('apply_patch' in source for source in judge):
            return None  # its verifier takes no patch, or has a reader of its own
        remarks = [
            f'{path.relative_to(env_dir).as_posix()} ({said})'
            for path in patches
            if path.is_file() and (said := _remark(path, files))
        ]
    except (ValueError, OSError):  # the other checks say why the folder does not load
        return None
    if not remarks:
        return None
    return (
        f'deepgym {version}, which made the QA report, did not read all of '
        f'{" and of ".join(remarks)}; {rerun}'
    )


def _remark(path: Path, files: dict[str, str]) -> str:
    """The reader's first remark on the patch at *path*, or why it refuses it. Empty if it reads the
    patch plainly, if the versions before it refused the patch too, and for a refused must_fail
    answer: it scores 0, as it may, however it was read before."""
    try:
        _, miscounted, apart = _patched(path.read_text(encoding='utf-8'), files)
    except ValueError as exc:
        said, may_fail = str(exc), path.parent.name == 'must_fail'
        return '' if may_fail or any(old in said for old in _REFUSED_BEFORE_TOO) else said
    return next(iter([*miscounted, *apart]), '')


def _digest(path: Path) -> str:
    """sha256 of *path*'s bytes and its permission bits in octal (a build copies both)."""
    return f'{file_sha256(path)} {stat.S_IMODE(path.stat().st_mode):o}'


def content_hashes(env_dir: Path) -> dict[str, str]:
    """Hash every file the env is made of: task, verifier, reference, metadata and the rest.

    That is every file under *env_dir*, hidden or not, ``__pycache__`` and nested
    ``.git`` directories included (a loader such as Harbor's uploads whole
    directories), except approval.json and the folder's own top-level ``.git``; plus
    each support file metadata.json lists, by itself or in a listed folder, even one
    outside the folder (keyed by its path from the folder). A symlink, to a file or a
    directory, is recorded as a link, never followed: approved folders hold none (see
    :func:`snapshot`), so adding one stales the approval.
    """
    hashes = {}
    for path in sorted(env_dir.rglob('*')):
        rel = path.relative_to(env_dir)
        if rel == Path(APPROVAL_FILE) or rel.parts[0] == '.git':
            continue
        if path.is_symlink():
            hashes[rel.as_posix()] = f'symlink to {os.readlink(path)}'
        elif path.is_dir():
            hashes[rel.as_posix()] = f'directory {stat.S_IMODE(path.stat().st_mode):o}'
        elif path.is_file():
            hashes[rel.as_posix()] = _digest(path)
    root = env_dir.resolve()
    for _, listed in support_file_paths(env_dir, _support_files(env_dir)):
        path = (env_dir / listed).resolve()
        if path.is_file():
            key = path.relative_to(root).as_posix() if path.is_relative_to(root) else listed
            hashes.setdefault(key, _digest(path))
    return hashes


def grading_files(env_dir: Path) -> dict[str, str]:
    """Hash each file of *env_dir* that its grades can hang on, as :func:`content_hashes` does: all
    but its controls, and what Python and a Mac's Finder leave behind."""
    return {
        name: digest
        for name, digest in content_hashes(env_dir).items()
        if not is_control(name)
        and not digest.startswith('directory ')
        and IGNORED_NAMES.isdisjoint(PurePosixPath(name).parts)
    }


_WITH_BITS = re.compile(r'(directory|[0-9a-f]{64}) ([0-7]+)')
"""What :func:`content_hashes` gives for a directory or a file, with its permission bits."""


def _anywhere(entry: str) -> str:
    """*entry*, one of :func:`content_hashes`, as it is on every machine. Who may read or write a
    file, or enter a directory, depends on the umask of whoever cloned the folder. Whether a file
    can be executed does not, and it changes what a script does."""
    if not (found := _WITH_BITS.fullmatch(entry)):
        return entry
    what, bits = found[1], int(found[2], 8)
    return what if what == 'directory' else f'{what} {bits & 0o7000:o} {bool(bits & 0o111)}'


def _each_once(hashes: dict[str, str], listed: Sequence[str]) -> dict[str, str]:
    """*hashes* without the second name of a file. Many apps on a Mac save an ``ü`` as two
    characters. If metadata.json has the one that was typed, in the name of that file or of its
    folder (*listed*), :func:`content_hashes` finds the file by both names. A clone has only one.
    Three names that look the same are no such case, but files on Linux."""
    letters = {name: unicodedata.normalize('NFC', name) for name in hashes}
    count = Counter(letters.values())
    twice = [name for name in hashes if count[letters[name]] == 2]
    typed = {name for name in twice if any(PurePosixPath(name).is_relative_to(x) for x in listed)}
    saved = {(letters[name], hashes[name]) for name in twice if name not in typed}
    return {
        name: entry
        for name, entry in hashes.items()
        if name not in typed or (letters[name], entry) not in saved
    }


def _closed(hashes: dict[str, str]) -> set[str]:
    """What of :func:`content_hashes` other users may not read."""
    found = ((name, _WITH_BITS.fullmatch(entry)) for name, entry in hashes.items())
    return {name for name, bits in found if bits and not int(bits[2], 8) & 0o004}


@contextlib.contextmanager
def snapshot(env_dir: Path, what: str = 'approval') -> Iterator[Path]:
    """Yield a private copy of *env_dir* (same folder name) for QA to run on. An error says that
    *what* needs it.

    Approval hashes come from this copy, so they describe exactly the files QA tested,
    even if the folder itself changes while QA runs. The copy is what gets checked, so
    nothing changes between the check and the run. It sits under the hidden runs root,
    so no solution QA runs locally can read the reference or verifier in it. Removed
    afterwards. The folder's own top-level ``.git``, which git can change at any moment, is no
    part of it, as :func:`content_hashes` doesn't count it, unless a support file is in there.

    Raises:
        DeepGymError: If the folder holds a symlink (QA would read a live file outside
            the copy), or a support file metadata.json lists lies outside the folder:
            an approval is evidence for a self-contained folder.
    """
    with tempfile.TemporaryDirectory(prefix='deepgym_approve_', dir=local_runs_root()) as parent:
        home = env_dir.resolve()
        copy = Path(parent, home.name)
        listed = (
            Path(os.path.relpath(home / name, home)).parts[:1] for name in _support_files(home)
        )
        unused = set() if ('.git',) in listed else {'.git'}
        shutil.copytree(
            env_dir,
            copy,
            symlinks=True,
            ignore=lambda folder, _: unused if Path(folder) == env_dir else set(),
        )
        (copy / APPROVAL_FILE).unlink(missing_ok=True)
        links = sorted(p.relative_to(copy).as_posix() for p in copy.rglob('*') if p.is_symlink())
        if links:
            raise DeepGymError(
                f'{what} needs a self-contained folder without symlinks, but {env_dir} has '
                f'{links}; replace them with the files'
            )
        root = copy.resolve()
        support = _support_files(copy)
        outside = [rel for rel in support if not (copy / rel).resolve().is_relative_to(root)]
        if outside:
            raise DeepGymError(
                f'{what} needs a self-contained folder, but support files {outside} are '
                f'outside {env_dir}; move them in'
            )
        yield copy


def folder_argument(folder: Path) -> str:
    """*folder* as an argument of a deepgym command: a relative one starts with ``./`` or
    ``../``, since a command refuses a bare name that a registered environment has as well."""
    bare = not folder.is_absolute() and folder.parts[:1] not in ((), ('..',))
    return shlex.quote(f'./{folder}' if bare else str(folder))


def gym_argument(gym: str | Path) -> str:
    """*gym*, a folder or the name that an environment is registered by, as such an argument. The
    name can hold anything that the folder's does, as in a set from somebody else."""
    return folder_argument(gym) if isinstance(gym, Path) else shlex.quote(gym)


def _approve_command(env_dir: Path) -> str:
    """How to approve the gym in *env_dir*, with QA where it can run for it."""
    command = ['deepgym qa', folder_argument(env_dir), *where_for_qa(env_dir)]
    return ' '.join([*command, '--approve --by NAME'])


def approve(
    env_dir: Path, report: QAReport, by: str, hashes: dict[str, str], lint: Sequence[str]
) -> Path:
    """Write a read-only approval.json for *report*, a QA run over the files in *hashes*.

    Args:
        env_dir: The environment folder.
        report: Its QA report; it must have passed.
        by: Who approves.
        hashes: :func:`content_hashes` of the :func:`snapshot` QA ran on.
        lint: The advisory verifier lint's warnings, recorded as advisory.

    Returns:
        Path of the written approval.json.

    Raises:
        DeepGymError: If the report didn't pass or lacks evidence an approval needs (see
            :func:`missing_evidence`), the files differ from what QA tested, or an
            approval already exists (approvals are never overwritten).
    """
    if report.status != 'pass':
        raise DeepGymError(f'QA result is {report.status}; only a passing report can be approved')
    if missing := missing_evidence(report):
        raise DeepGymError(f'an approval needs {", ".join(missing)} to pass; they did not run')
    rerun = f'run {_approve_command(env_dir)}'
    if problem := _rules_problem(report.rules_version, rerun):
        raise DeepGymError(f'the QA report cannot be approved: {problem}')
    if content_hashes(env_dir) != hashes:
        raise DeepGymError(f'files in {env_dir} differ from what QA tested; run QA again')
    path = env_dir / APPROVAL_FILE
    # An approval is shared, so the folders of this computer are taken out of its texts. The report
    # saved under ~/.deepgym/qa keeps them.
    hide = partial(without_local_paths, folders=folders_of_this_run(env_dir))
    shared = report.model_copy(update={'folder': None}).model_dump(mode='json')
    approval = Approval(
        environment=report.environment,
        approved_by=by,
        approved_at=datetime.now(timezone.utc),
        deepgym_version=__version__,
        hashes=hashes,
        report=QAReport.model_validate(map_json(shared, lambda text, _: hide(text))),
        lint=LintRecord(warnings=[hide(warning) for warning in lint]),
    )
    try:
        write_atomically(path, approval.model_dump_json(indent=2) + '\n', exclusive=True)
    except FileExistsError as exc:
        raise DeepGymError(
            f'{path} already exists and approvals are never overwritten; '
            'delete it to approve the current files'
        ) from exc
    path.chmod(0o444)
    return path


def approval_check(env_dir: Path) -> QACheck:
    """Check that approval.json, if any, still matches every file in *env_dir*."""
    try:
        return read_approval(env_dir)[0]
    except OSError as exc:
        return QACheck(name='approval', status='fail', details=f'a file cannot be read: {exc}')


def read_approval(env_dir: Path) -> tuple[QACheck, Approval | None]:
    """:func:`approval_check` of *env_dir*, and the approval record it read, if it read one."""
    path = env_dir / APPROVAL_FILE
    if not path.is_file():
        details = (
            f'not approved yet: {_approve_command(env_dir)} once it passes; for a reference in '
            'Python or JSON add --mutants, which also tries broken versions of it'
        )
        return QACheck(name='approval', status='skip', details=details), None
    try:
        approval = Approval.model_validate_json(path.read_text(encoding='utf-8'))
    except ValueError as exc:
        details = f'{APPROVAL_FILE} is invalid: {exc}'
        return QACheck(name='approval', status='fail', details=details), None
    return _check_approval(env_dir, approval), approval


def _check_approval(env_dir: Path, approval: Approval) -> QACheck:
    """Check that *approval*, read from *env_dir*, still approves it."""
    if approval.report.status != 'pass':
        details = (
            f'{APPROVAL_FILE} holds a QA report that did not pass ({approval.report.status}), '
            'so it approves nothing'
        )
        return QACheck(name='approval', status='fail', details=details)
    if missing := missing_evidence(approval.report):
        details = f'{APPROVAL_FILE} holds a report where {", ".join(missing)} did not pass'
        return QACheck(name='approval', status='fail', details=details)
    rerun = f'delete {APPROVAL_FILE}, then run {_approve_command(env_dir)}'
    if problem := _rules_problem(approval.report.rules_version, rerun):
        return QACheck(name='approval', status='fail', details=f'{APPROVAL_FILE}: {problem}')
    files, support = content_hashes(env_dir), _support_files(env_dir)
    now, then = (
        {
            name: _anywhere(entry)
            for name, entry in _each_once(hashes, support).items()
            if name != FROZEN_FILE
        }
        for hashes in (files, approval.hashes)
    )
    found = changes(then, now)
    if any(found.values()):
        listed = '; '.join(f'{kind}: {", ".join(rels)}' for kind, rels in found.items() if rels)
        details = (
            f'{APPROVAL_FILE} no longer matches the files ({listed}); re-run QA, delete '
            f'{APPROVAL_FILE} and approve again'
        )
        return QACheck(name='approval', status='fail', details=details)
    if problem := _reading_problem(env_dir, approval.deepgym_version, rerun):
        return QACheck(name='approval', status='fail', details=f'{APPROVAL_FILE}: {problem}')
    details = (
        f'approved by {approval.approved_by} on {approval.approved_at:%Y-%m-%d} with deepgym '
        f'{approval.deepgym_version} under QA rules version {approval.report.rules_version}; '
        f'all {len(now)} file hashes match'
    )
    if approval.report.not_run:
        details += f'; checks that did not run: {", ".join(approval.report.not_run)}'
    if opened := sorted(_closed(approval.hashes) & (files.keys() - _closed(files))):
        details += (
            f'; other users could not read these then, and can here: {some(opened)}. If your '
            'image copies them, set their rights in the Dockerfile'
        )
    return QACheck(name='approval', status='pass', details=details)
