"""Evidence required before an agent-authored gym can pass the builder."""

import contextlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Iterator
from difflib import unified_diff
from pathlib import Path

from deepgym.core import DeepGym
from deepgym.factory.approval import APPROVAL_FILE, content_hashes, missing_evidence, snapshot
from deepgym.factory.patch_controls import isolated_hunk_controls
from deepgym.factory.scaffold_controls import SCAFFOLD_CONTROL_PREFIX, scaffold_zero_controls
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.qa import QACheck, QAOptions, QAReport, run_qa
from deepgym.qa.agents import do_everything, no_room
from deepgym.qa.checks import stub_solution
from deepgym.qa.controls import BUILDER_BASELINE, BUILDER_UNRELATED_EDIT
from deepgym.qa.episode_mutants import coding_episode
from deepgym.qa.file_changes import file_changes
from deepgym.qa.gate import reference_mutation_check
from deepgym.qa.report import MUTANTS_CHECK
from deepgym.registry import load_environment_dir
from deepgym.solution_runtime import apply_patch

_BASELINE = Path('controls', 'must_fail', BUILDER_BASELINE)
_UNRELATED_EDIT = _BASELINE.with_name(BUILDER_UNRELATED_EDIT)
ARTIFACT_COVERAGE = 'wrong_artifact_coverage'


@contextlib.contextmanager
def open_directory(name: str | Path, parent: int | None = None) -> Iterator[int]:
    """Pin a directory without following the final component if it was replaced by a link."""
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def _no_approval(folder: Path) -> None:
    """An approval must come from a reviewer after authoring."""
    path = folder / APPROVAL_FILE
    if path.exists() or path.is_symlink():
        raise ValueError(f'Agent-authored gym contains {path}. Human approval is a separate step.')


# Every git directory holds HEAD itself, wherever its objects and refs live; commondir and
# config.worktree link a worktree's git directory to a shared one. macOS ignores case.
_GIT_NAMES = frozenset({'.git', 'head', 'commondir', 'config.worktree'})


def _git_entries(folder: Path, names: list[str]) -> list[Path]:
    return [folder / name for name in names if name.casefold() in _GIT_NAMES]


def _gitdir_pointer(path: Path) -> bool:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except OSError:
        return False
    with os.fdopen(fd, 'rb') as handle:
        return stat.S_ISREG(os.fstat(fd).st_mode) and handle.read(7) == b'gitdir:'


def copy_file(parent: int, name: str, target: Path) -> None:
    """Copy one regular, single-link file without following a link or blocking on a pipe."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=parent), 'rb') as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f'{name} must be a regular file without links to other files')
        with target.open('xb') as out:
            shutil.copyfileobj(source, out)
        target.chmod(stat.S_IMODE(info.st_mode))


def copy_tree(source: int, dest: Path) -> None:
    """Copy the folder open at *source* into the new folder *dest*, refusing symlinks."""

    def onerror(exc: OSError) -> None:
        raise exc

    dest.mkdir(parents=True)
    for rel, dirs, files, fd in os.fwalk('.', dir_fd=source, onerror=onerror):
        for directory in dirs:
            if not stat.S_ISDIR(os.stat(directory, dir_fd=fd, follow_symlinks=False).st_mode):
                raise ValueError(f'Gym directory is a symlink: {directory}')
            (dest / rel / directory).mkdir()
        for file in files:
            copy_file(fd, file, dest / rel / file)


def deliver(workspace: Path, name: str) -> Path:
    """Copy envs/NAME and SOURCE.md into a new folder beside *workspace* and return the gym.

    The agent cannot write beside its workspace, so a process it left running cannot change
    the copy. QA runs on the copy, and the copy is what the build delivers for approval.
    """
    root = Path(tempfile.mkdtemp(prefix=f'{workspace.name}-gym-', dir=workspace.parent))
    gym = root / 'envs' / name
    try:
        with (
            open_directory(workspace) as top,
            open_directory('envs', top) as envs,
            open_directory(name, envs) as source,
        ):
            copy_tree(source, gym)
            with contextlib.suppress(FileNotFoundError):
                copy_file(top, 'SOURCE.md', root / 'SOURCE.md')
        reject_repository_data(gym)
    except BaseException as exc:
        shutil.rmtree(root)  # Nothing rejected, such as planted Git metadata, stays delivered.
        if isinstance(exc, OSError):
            raise ValueError(f'Could not copy the gym out of {workspace}: {exc}') from exc
        if isinstance(exc, ValueError):  # Name the paths the user can still find.
            raise ValueError(str(exc).replace(str(root), str(workspace))) from exc
        raise
    return gym


def reject_repository_data(gym: Path) -> None:
    """Refuse a gym where git could find a repository: in it, or in envs/ or the workspace.

    Any entry named .git, HEAD, commondir or config.worktree (any case, any type), or a
    gitdir: pointer file, would let a later git command or a git-aware shell prompt run
    the config next to it.
    """
    found = []
    for folder in (gym.parent.parent, gym.parent):
        found += _git_entries(folder, os.listdir(folder))
    for folder, dirs, files in os.walk(gym):
        here = Path(folder)
        found += _git_entries(here, dirs + files)
        found += [here / name for name in files if _gitdir_pointer(here / name)]
    if found:
        listed = ', '.join(sorted({str(path) for path in found}))
        raise ValueError(
            f'Agent-authored gym holds what looks like Git metadata: {listed}. A git command '
            'or git-aware shell prompt there could run its config. Remove it and rerun the build.'
        )


def _patch_shortcuts(env: Environment) -> dict[Path, str]:
    """Produce an identity patch and a cosmetic change to a file the reference fixes."""
    files = env.patch_files
    reference = env.reference_solution or ''
    fixed = apply_patch(reference, files)
    target = next((path for path in files if fixed[path] != files[path]), None)
    if target is None:
        raise ValueError('the reference leaves the baseline unchanged')
    # Keep the persisted identity patch stable across builder versions.
    line, ending, _ = files[target].partition('\n')
    marker = '' if ending else '\\ No newline at end of file\n'
    hunk = (
        f'@@ -1 +1 @@\n-{line}\n{marker}+{line}\n{marker}' if files[target] else '@@ -0,0 +0,0 @@\n'
    )
    patch = f'--- a/{target}\n+++ b/{target}\n{hunk}'
    if apply_patch(patch, files) != files:
        raise ValueError('the generated control changed the baseline')
    original = files[target]
    newline = '\r\n' if line.endswith('\r') else '\n'
    suffix = Path(target).suffix.lower()
    if suffix in {'.py', '.sh', '.rb', '.toml', '.yaml', '.yml'}:
        extra = '# No implementation change.'
    elif suffix in {'.c', '.h', '.cpp', '.go', '.java', '.js', '.rs', '.ts'}:
        extra = '// No implementation change.'
    else:
        extra = ''  # Use a blank line in formats with no known comment syntax.
    separator = newline if original and not original.endswith('\n') else ''
    edited = original + separator + extra + newline
    delta = unified_diff(
        original.splitlines(keepends=True),
        edited.splitlines(keepends=True),
        fromfile=f'a/{target}',
        tofile=f'b/{target}',
    )
    cosmetic = ''.join(
        part if part.endswith('\n') else f'{part}\n\\ No newline at end of file\n' for part in delta
    )
    expected = {**files, target: edited}
    if expected == fixed or apply_patch(cosmetic, files) != expected:
        raise ValueError('cannot establish an unrelated edit distinct from the reference fix')
    return {_BASELINE: patch, _UNRELATED_EDIT: cosmetic, **isolated_hunk_controls(reference, files)}


def _shortcuts(folder: Path, env: Environment | MultiTurnEnvironment) -> dict[Path, str]:
    """Build baseline answers independently of the authored shortcut."""
    if isinstance(env, MultiTurnEnvironment):
        if reason := no_room(env):
            raise ValueError(reason)
        actions = do_everything(env)
        if not any(action.action_type != 'done' for action in actions):
            raise ValueError('the allowed actions provide no busy episode distinct from quitting')
        answer = json.dumps([action.model_dump(exclude_defaults=True) for action in actions]) + '\n'
    elif (folder / 'reference_solution.py').is_file() and env.language == 'python':
        stubs = stub_solution(env.reference_solution or '')
        # A script still produces a fixed output even when it exposes no functions.
        answer = stubs + "if __name__ == '__main__':\n    print(0)\n"
    elif (folder / 'reference_solution.diff').is_file():
        return _patch_shortcuts(env)
    else:
        raise ValueError('no independent shortcut is available for this answer format')
    return {_BASELINE: answer}


def _persist(folder: int, answer: str, path: Path = _BASELINE) -> None:
    """Install the baseline exactly once, preserving an identical file on repeated QA."""
    data = answer.encode('utf-8')
    with contextlib.ExitStack() as stack:
        for name in path.parent.parts:
            with contextlib.suppress(FileExistsError):
                os.mkdir(name, dir_fd=folder)
            folder = stack.enter_context(open_directory(name, folder))
        name = path.name
        try:
            fd = os.open(
                name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=folder
            )
        except FileExistsError:
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with os.fdopen(os.open(name, flags, dir_fd=folder), 'rb') as existing:
                info = os.fstat(existing.fileno())
                if (
                    stat.S_ISREG(info.st_mode)
                    and info.st_nlink == 1
                    and info.st_size == len(data)
                    and existing.read() == data
                ):
                    return
            raise ValueError(f'Conflicting or stale builder control at {path}')
        try:
            with os.fdopen(fd, 'wb') as out:
                out.write(data)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(name, dir_fd=folder)
            raise


def _evidence(
    copy: Path,
    source_note: Path,
    report: QAReport,
    env: Environment | MultiTurnEnvironment,
    dg: DeepGym,
) -> list[QACheck]:
    """Require both the authored shortcut and independent checks for the actual answer format."""
    missing = missing_evidence(report)
    if (
        source_note.is_symlink()
        or not source_note.is_file()
        or not source_note.read_text(encoding='utf-8').strip()
    ):
        missing.append('historical evidence in SOURCE.md at the workspace root')
    if not any(
        p.is_file() and not p.name.casefold().startswith(('.', SCAFFOLD_CONTROL_PREFIX))
        for p in (copy / 'controls' / 'must_zero').glob('*')
    ):
        missing.append('a shortcut in controls/must_zero/')

    required = {'controls', 'empty_fails'}
    checks = list(report.checks)
    if isinstance(env, MultiTurnEnvironment):
        required.update(('busy_fails', 'random_fails'))
        if coding_episode(env, require_known_output=True):
            required.update(('reference_execution', MUTANTS_CHECK))
    else:
        path = env.reference_solution_path
        patch = path is not None and path.suffix == '.diff'
        if not patch:
            required.add('hack_resistant')
        if patch or (path is not None and env.language == 'python'):
            mutants = reference_mutation_check(env, dg)
            checks.append(mutants)
            if mutants.status == 'skip':
                missing.append(mutants.name)
    missing.extend(sorted(required - {c.name for c in checks if c.passed}))
    if missing:
        checks.append(
            QACheck(
                name='build_evidence',
                status='inconclusive',
                details='Missing: ' + ', '.join(missing),
            )
        )
    return checks


def gate_build(gym: Path, mode: str, source_note: Path) -> QAReport:
    """Run native QA against a self-contained copy and require all authoring evidence."""
    if os.name != 'posix':
        raise ValueError('Builder QA needs POSIX directory file descriptors to install its control')
    gym = gym.absolute()
    _no_approval(gym)
    reject_repository_data(gym)
    with (
        open_directory(gym.parent.parent) as workspace,
        open_directory(gym.parent.name, workspace) as envs,
        open_directory(gym.name, envs) as output,
        snapshot(gym) as copy,
    ):
        check_writes = False
        artifact_coverage = None
        try:
            env = load_environment_dir(copy)
            check_writes = isinstance(env, MultiTurnEnvironment) and coding_episode(
                env, require_known_output=True
            )
            if isinstance(env, MultiTurnEnvironment) and not check_writes:
                paths = sorted(
                    {
                        change.path
                        for action in env.reference_actions or ()
                        for change in file_changes(action)
                    }
                )
                artifacts = ', '.join(paths) or 'the delivered output'
                artifact_coverage = QACheck(
                    name=ARTIFACT_COVERAGE,
                    status='inconclusive',
                    details=f'No independent wrong-artifact check covered {artifacts}. '
                    'Please review verifier.py and add discriminating must_zero controls '
                    'before approving.',
                )
            shortcuts = _shortcuts(copy, env) | scaffold_zero_controls(copy, env)
        except (OSError, ValueError) as exc:
            unavailable = QACheck(
                name='independent_shortcut_fails', status='inconclusive', details=str(exc)
            )
            shortcuts = {}
        else:
            for pattern in (
                'controls/must_fail/deepgym_hunk_*',
                f'controls/must_zero/{SCAFFOLD_CONTROL_PREFIX}*',
            ):
                for previous in copy.glob(pattern):
                    if previous.relative_to(copy) not in shortcuts:
                        raise ValueError(f'Stale builder control: {previous.relative_to(copy)}')
            with open_directory(copy) as private:
                for path, answer in shortcuts.items():
                    _persist(private, answer, path)
                    _persist(output, answer, path)
        tested = content_hashes(copy)
        dg = DeepGym(mode=mode)
        report = run_qa(copy, dg, QAOptions(mutants=check_writes))
        if report.passed:
            if not shortcuts:
                checks = [*report.checks, unavailable]
            else:
                checks = _evidence(copy, source_note, report, env, dg)
            report = report.model_copy(update={'checks': checks})
        if artifact_coverage is not None:
            report = report.model_copy(update={'checks': [*report.checks, artifact_coverage]})
        _no_approval(copy)
        _no_approval(gym)
        if content_hashes(copy) != tested or content_hashes(gym) != tested:
            raise ValueError(f'{gym} changed during QA. Run QA again.')
    return report
