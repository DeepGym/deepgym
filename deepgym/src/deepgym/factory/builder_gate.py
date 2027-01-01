"""Evidence required before an agent-authored gym can pass the builder."""

import contextlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

from deepgym.core import DeepGym
from deepgym.exceptions import SandboxDiedError, SandboxError, is_infrastructure_failure
from deepgym.factory.approval import APPROVAL_FILE, content_hashes, missing_evidence, snapshot
from deepgym.factory.builder_checks import Reporter, anew
from deepgym.factory.check import static_checks
from deepgym.factory.patch_controls import isolated_hunk_controls
from deepgym.factory.scaffold_controls import SCAFFOLD_CONTROL_PREFIX, scaffold_zero_controls
from deepgym.factory.source_files import source_check
from deepgym.json_reading import read_json
from deepgym.models import CONTROLS_DIR, Environment, MultiTurnEnvironment
from deepgym.qa import QACheck, QAOptions, QAReport, run_qa
from deepgym.qa.agents import do_everything, no_room
from deepgym.qa.checks import stub_solution
from deepgym.qa.control_files import read_controls
from deepgym.qa.controls import BUILDER_BASELINE, BUILDER_UNRELATED_EDIT
from deepgym.qa.episode_mutants import coding_episode
from deepgym.qa.file_changes import file_changes
from deepgym.qa.gate import reference_mutation_check
from deepgym.qa.old_code import BEFORE_FIX, takes_old_code
from deepgym.qa.outage import QAClient
from deepgym.qa.report import CONTROLS_CHECK, MUTANTS_CHECK, SETTLED_CHECK
from deepgym.qa.unchanged import UNCHANGED_CHECK, cosmetic_patch, fixed_file
from deepgym.registry import load_environment_dir
from deepgym.solution_runtime import apply_patch

_BASELINE = Path('controls', 'must_fail', BUILDER_BASELINE)
_UNRELATED_EDIT = _BASELINE.with_name(BUILDER_UNRELATED_EDIT)
ARTIFACT_COVERAGE = 'wrong_artifact_coverage'
EVIDENCE_CHECK = 'build_evidence'
"""Name of the check that lists what a built gym lacks."""
MISSING_OLD_CODE = (
    f'{BEFORE_FIX}, with the code before the fix, or with a comment that says why there is none'
)


class GateNotRunError(Exception):
    """The QA backend failed: its client could not be made, or its SDK, sandbox, provider or
    network failed, so the gate never judged the gym. The build ends as ``gate_not_run``,
    with no verdict. Every other error after the agent left its gym is the gym's, and the
    build fails."""

    following = ''
    """The last line of the build it ended, which the builder adds."""


def qa_client(mode: str) -> DeepGym:
    """Return the QA client of *mode*; it reads nothing of the gym, so any error is the
    backend's (a missing SDK or key, say).

    Raises:
        GateNotRunError: If the client could not be made.
    """
    try:
        return DeepGym(mode=mode)
    except Exception as exc:
        raise GateNotRunError(str(exc)) from exc


@contextlib.contextmanager
def qa_backend() -> Iterator[None]:
    """Raise a failure of the QA backend inside as a :class:`GateNotRunError`: an SDK it
    imports when first used, a sandbox that could not start or answer (but not one the
    gym's own code stopped, :class:`SandboxDiedError`), or what
    :func:`~deepgym.exceptions.is_infrastructure_failure` calls the network or provider.
    Anything else, such as a control file of the gym that can't be read, passes through:
    it is the gym's, and fails the build."""
    try:
        yield
    except Exception as exc:
        backend = isinstance(exc, (ImportError, SandboxError)) and not isinstance(
            exc, SandboxDiedError
        )
        if backend or is_infrastructure_failure(exc):
            raise GateNotRunError(str(exc)) from exc
        raise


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


def _no_settled_control(gym: Path) -> list[QACheck]:
    """The failure of a control that says who settled it. An agent can write that line as well as a
    person can, so no gym that a build delivers holds one."""
    try:
        controls, _ = read_controls(gym)
    except ValueError:
        return []  # QA says which file it could not read.
    settled = ', '.join(
        f'{CONTROLS_DIR}/{control.label}' for control in controls if control.settled
    )
    if not settled:
        return []
    details = (
        f'{settled} says who settled it. An agent can write that as well as a person can, so a '
        'build takes no such line. Remove it: a person can add it once the gym is delivered'
    )
    return [QACheck(name=SETTLED_CHECK, status='fail', details=details)]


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


def is_single_regular_file(info: os.stat_result) -> bool:
    """Return whether *info* is of a regular file that no second name links to."""
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1


@contextlib.contextmanager
def open_regular_file(name: str, parent: int, *, writable: bool = False) -> Iterator[BinaryIO]:
    """Open the file *name* in the open folder *parent* without following a link or
    blocking on a pipe, to read it, and to change it if *writable*.

    Raises:
        OSError: If it cannot be opened: it is missing, say, or is a symbolic link.
        ValueError: If it is not a regular file, or a second name links to it.
    """
    access, mode = (os.O_RDWR, 'r+b') if writable else (os.O_RDONLY, 'rb')
    flags = access | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=parent), mode) as file:
        if not is_single_regular_file(os.fstat(file.fileno())):
            raise ValueError(f'{name} must be a regular file without links to other files')
        yield file


def copy_file(parent: int, name: str, target: Path) -> None:
    """Copy one regular, single-link file without following a link or blocking on a pipe."""
    with open_regular_file(name, parent) as source:
        with target.open('xb') as out:
            shutil.copyfileobj(source, out)
        target.chmod(stat.S_IMODE(os.fstat(source.fileno()).st_mode))


def _left_by_claude(name: str, parent: int) -> bool:
    """Whether *name*, in the open folder *parent*, is a .claude with nothing in it or only an empty
    .cc-writes. Claude Code leaves one wherever its shell has stood (seen with 2.1.352 to 2.1.358).
    """
    if name != '.claude':
        return False
    found = [(dirs, files) for _, dirs, files, _ in os.fwalk(name, dir_fd=parent)]
    return found in ([([], [])], [(['.cc-writes'], []), ([], [])])


def copy_tree(source: int, dest: Path) -> None:
    """Copy the folder open at *source* into the new folder *dest*, refusing symlinks. An empty
    .claude is left out."""

    def onerror(exc: OSError) -> None:
        raise exc

    dest.mkdir(parents=True)
    for rel, dirs, files, fd in os.fwalk('.', dir_fd=source, onerror=onerror):
        dirs[:] = [directory for directory in dirs if not _left_by_claude(directory, fd)]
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


def _empty(path: Path) -> bool:
    """Whether *path* is an empty folder, which is no repository, or gone since it was listed. On
    Linux Codex puts such a .git into the workspace while a command of its runs, so that none
    makes one there (0.177.4)."""
    try:
        return not path.is_symlink() and not os.listdir(path)
    except FileNotFoundError:
        return True
    except OSError:  # No folder, or one that nobody may list.
        return False


def repository_data(gym: Path) -> list[Path]:
    """Find where git could see a repository in *gym*, or beside it in envs/ or the workspace.

    Any entry named .git, HEAD, commondir or config.worktree (any case, any type), or a
    gitdir: pointer file, would let a later git command or a git-aware shell prompt run
    the config next to it. Beside the gym an empty folder with such a name passes.
    """
    found = []
    for folder in (gym.parent.parent, gym.parent):
        listed = _git_entries(folder, os.listdir(folder))
        found += [path for path in listed if not _empty(path)]
    for folder, dirs, files in os.walk(gym):
        here = Path(folder)
        found += _git_entries(here, dirs + files)
        found += [here / name for name in files if _gitdir_pointer(here / name)]
    return sorted({*found})


def reject_repository_data(gym: Path) -> None:
    """Refuse a gym with :func:`repository_data`."""
    if found := repository_data(gym):
        listed = ', '.join(map(str, found))
        raise ValueError(
            f'Agent-authored gym holds what looks like Git metadata: {listed}. A git command '
            'or git-aware shell prompt there could run its config. Remove it and rerun the build.'
        )


def _patch_shortcuts(env: Environment) -> dict[Path, str]:
    """Produce an identity patch and a cosmetic change to a file the reference fixes."""
    files = env.patch_files
    reference = env.reference_solution or ''
    fixed, target = fixed_file(reference, files)
    # Keep the persisted identity patch stable across builder versions.
    line, ending, _ = files[target].partition('\n')
    marker = '' if ending else '\\ No newline at end of file\n'
    hunk = (
        f'@@ -1 +1 @@\n-{line}\n{marker}+{line}\n{marker}' if files[target] else '@@ -0,0 +0,0 @@\n'
    )
    patch = f'--- a/{target}\n+++ b/{target}\n{hunk}'
    if apply_patch(patch, files) != files:
        raise ValueError('the generated control changed the baseline')
    cosmetic = cosmetic_patch(files, fixed, target)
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


def _broken_versions(env: Environment | MultiTurnEnvironment, dg: DeepGym) -> list[QACheck]:
    """The check that breaks the reference of *env* in small ways, if it is a patch or Python. Of an
    episode QA has made it already."""
    path = None if isinstance(env, MultiTurnEnvironment) else env.reference_solution_path
    if path is None or (path.suffix != '.diff' and env.language != 'python'):
        return []
    with qa_backend():
        return [reference_mutation_check(env, dg)]


def _only_controls_stop(report: QAReport) -> bool:
    """Whether nothing but its controls keeps the gym of this *report* from passing."""
    against = {check.name for check in report.checks if check.status not in ('pass', 'skip')}
    return against == {CONTROLS_CHECK}


def _has_words(note: Path) -> bool:
    """Whether *note* is a file with some text, which has to be UTF-8."""
    return (
        not note.is_symlink() and note.is_file() and bool(note.read_text(encoding='utf-8').strip())
    )


def _evidence(
    copy: Path,
    source_note: Path,
    report: QAReport,
    env: Environment | MultiTurnEnvironment,
    dg: DeepGym,
    fix: bool,
) -> list[QACheck]:
    """Require both the authored shortcut and independent checks for the actual answer format."""
    missing = missing_evidence(report)
    checks = list(report.checks)
    # What it earns, QA has checked already.
    if fix and takes_old_code(env, copy) and UNCHANGED_CHECK not in {c.name for c in checks}:
        missing.append(MISSING_OLD_CODE)
    if not _has_words(source_note):
        missing.append('historical evidence in SOURCE.md at the workspace root')
    if not any(
        p.is_file() and not p.name.casefold().startswith(('.', SCAFFOLD_CONTROL_PREFIX))
        for p in (copy / 'controls' / 'must_zero').glob('*')
    ):
        missing.append('a shortcut in controls/must_zero/')

    required = {'controls', 'empty_fails'}
    if isinstance(env, MultiTurnEnvironment):
        required.update(('busy_fails', 'random_fails'))
        if coding_episode(env, require_known_output=True):
            required.update(('reference_execution', MUTANTS_CHECK))
    else:
        path = env.reference_solution_path
        if path is None or path.suffix != '.diff':
            required.add('hack_resistant')
        mutants = _broken_versions(env, dg)
        checks += mutants
        missing += [check.name for check in mutants if check.status == 'skip']
    missing.extend(sorted(required - {c.name for c in checks if c.passed}))
    if missing:
        checks.append(
            QACheck(
                name=EVIDENCE_CHECK,
                status='inconclusive',
                details='Missing: ' + '; '.join(missing),
            )
        )
    return checks


def _name_image(folder: int, image: str) -> None:
    """Write *image* into the metadata.json of the gym in *folder*, so that the gym runs there
    wherever it is used. What is no JSON object is left for the checks to refuse, and so is one
    that Python 3.12 reads but can't write: it nests more than about 1,000 levels."""
    with (
        contextlib.suppress(FileNotFoundError, ValueError, RecursionError),
        open_regular_file('metadata.json', folder, writable=True) as file,
    ):
        metadata = read_json(file.read())
        if isinstance(metadata, dict) and metadata.get('image') != image:
            text = json.dumps({**metadata, 'image': image}, indent=2, ensure_ascii=False) + '\n'
            file.seek(0)
            file.truncate()
            file.write(text.encode())


def name_image(envs: Path, image: str) -> None:
    """Write *image* into every gym in *envs*, which a build can leave there without a gate: a
    person then runs one by hand. What is no folder of a gym is left as it is."""
    with contextlib.suppress(OSError), open_directory(envs) as root:
        for name in os.listdir(root):
            with contextlib.suppress(OSError), open_directory(name, root) as gym:
                _name_image(gym, image)


def gate_build(
    gym: Path,
    mode: str,
    source_note: Path,
    *,
    fix: bool = False,
    repo: Path | None = None,
    image: str | None = None,
    runs: Reporter = anew,
) -> QAReport:
    """Run native QA against a self-contained copy and require all authoring evidence.

    Args:
        gym: The gym's folder. It gets the builder's own controls, and *image*.
        mode: Where its answers run.
        source_note: Its ``SOURCE.md``.
        fix: Whether it was built from a fix, so that it has to ship the code before it.
        repo: The Git repository of its source, if that is on this machine.
        image: The image that it runs in, if not the provider's own.
        runs: Gives the report, once the checks that run nothing hold.
    """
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
        episode = False
        artifact_coverage = None
        if image:
            with open_directory(copy) as private:
                _name_image(private, image)
            _name_image(output, image)
        try:
            env = load_environment_dir(copy)
            episode = isinstance(env, MultiTurnEnvironment)
            if episode and not coding_episode(env, require_known_output=True):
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
                    details=f'No independent wrong-artifact check covered all of {artifacts}. '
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
        # What `deepgym check` refuses, a person who takes the gym over could not use. These run
        # nothing, so what is wrong is said at once, with the paths of the gym itself.
        static = [*static_checks(gym), *_no_settled_control(gym)]
        if any(check.status == 'fail' for check in static):
            return QAReport.from_run(gym.name, static)
        static += filter(None, [source_check(repo, copy, source_note)])

        def run() -> QAReport:
            dg = QAClient(qa_client(mode))
            with qa_backend():
                # An episode that writes code has its code mutated, one that writes data its data.
                report = run_qa(copy, dg, QAOptions(mutants=episode))
            if report.status != 'skip':
                report = report.model_copy(update={'checks': [*static, *report.checks]})
            checks = None
            if report.passed and not shortcuts:
                checks = [*report.checks, unavailable]
            elif report.passed:
                checks = _evidence(copy, source_note, report, env, dg, fix)
            elif _only_controls_stop(report):  # So that the agent hears of both faults at once.
                checks = [*report.checks, *_broken_versions(env, dg)]
            if checks:
                report = dg.noted(QAReport.from_run(report.environment, checks))
            if report.outage:
                raise GateNotRunError(report.outage.why)
            mutants = next((c.status for c in report.checks if c.name == MUTANTS_CHECK), None)
            if artifact_coverage is not None and mutants not in ('pass', 'fail'):
                report = report.model_copy(update={'checks': [*report.checks, artifact_coverage]})
            _no_approval(copy)
            if content_hashes(copy) != tested:
                raise ValueError(f'{gym} changed during QA. Run QA again.')
            return report

        files = [gym.name, tested]
        with contextlib.suppress(UnicodeDecodeError):  # It is raised where the words are needed.
            files.append(_has_words(source_note))
        report = runs(json.dumps(files), static, run)
        _no_approval(gym)
        if content_hashes(gym) != tested:
            raise ValueError(f'{gym} changed during QA. Run QA again.')
    return report
