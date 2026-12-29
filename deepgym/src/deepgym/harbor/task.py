"""One Harbor task folder, read and validated.

A task is ``instruction.md``, ``task.toml``, ``tests/test.sh`` (writes a reward under
``/logs/verifier/``), an optional ``solution/solve.sh``, and either a prebuilt
``[environment].docker_image`` or an ``environment/Dockerfile``.
Tasks can declare which artifacts reach a separate verifier and provide its image
or ``tests/Dockerfile`` (https://docs.harborframework.com/tasks/overview).
DeepGym reads single-step Linux tasks and ignores task.toml fields it doesn't use.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import os
import re
import stat
import sys
import tarfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializationInfo,
    StrictBool,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)

from deepgym.file_hashing import file_sha256
from deepgym.folder_links import refuse_link_outside
from deepgym.harbor.collect import CollectHook
from deepgym.harbor.resources import ResourceTable
from deepgym.models import DIFFICULTIES, Difficulty, fingerprinting, stays_inside
from deepgym.sandboxes.protocol import SandboxResources
from deepgym.session import check_workdir

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

NetworkMode = Literal['public', 'no-network', 'allowlist']
VerifierMode = Literal['shared', 'separate']

STAGING_DIR = '/opt/deepgym-harbor'
"""Where the agent's script and the tests' archive are uploaded."""

HARNESS_PATHS = ('/logs', '/tests', '/solution', STAGING_DIR)
"""Folders the harness writes; a work directory must neither hold nor sit in one."""

_ARTIFACT_RESERVED = (*HARNESS_PATHS, '/home/dgagent')

# Harbor drops leading markdown comments (canary strings) from the instruction.
_LEADING_COMMENTS = re.compile(r'\A(?:\s*<!--.*?-->)+\s*', re.DOTALL)
# A [verifier].env name tests/test.sh can get: a shell identifier, matched whole.
_ENV_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')


def pack_files(files: Mapping[str, bytes]) -> bytes:
    """Return *files* (relative path -> content) as a gzipped tar, every file mode 755.

    The same files give the same bytes on any Python with the same zlib: the gzip header's
    time is 0, not now, and the level is pinned (Python 3.15 lowers the default).
    """
    buffer = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=buffer, mode='wb', compresslevel=9, mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode='w') as archive,
    ):
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o755
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


class _Table(BaseModel):
    """A task.toml table: DeepGym validates the fields it reads and ignores the rest."""

    model_config = ConfigDict(extra='ignore', frozen=True)


class HarborArtifact(_Table):
    """One path collected from the agent and restored at its source path in the verifier."""

    source: str = Field(min_length=1)
    destination: str | None = None
    """Optional host-side collection name; it does not relocate the verifier's copy."""
    exclude: tuple[str, ...] = ()
    service: Literal['main'] | None = None

    @model_validator(mode='before')
    @classmethod
    def string_entry(cls, value: object) -> object:
        return {'source': value} if isinstance(value, str) else value

    @field_validator('source')
    @classmethod
    def checked_source(cls, value: str) -> str:
        path = PurePosixPath(value)
        if '\0' in value or '..' in path.parts:
            raise ValueError('artifact source cannot contain NUL or a parent path component')
        if path.is_absolute():
            return check_workdir(value, _ARTIFACT_RESERVED, output=True)
        return str(path)

    @field_validator('destination')
    @classmethod
    def checked_destination(cls, value: str | None) -> str | None:
        if not value:
            return None
        path = PurePosixPath(value)
        if (
            not stays_inside(value)
            or '\0' in value
            or '\\' in value
            or path.parts[0] == 'manifest.json'
        ):
            raise ValueError('artifact destination must name a relative collection path')
        return str(path)

    @field_validator('exclude')
    @classmethod
    def checked_exclude(cls, patterns: tuple[str, ...]) -> tuple[str, ...]:
        if any('\0' in pattern for pattern in patterns):
            raise ValueError('artifact exclude pattern cannot contain NUL')
        return patterns

    def resolved_source(self, workdir: str) -> str:
        """Resolve the declared path relative to the agent's workdir and guard the destination."""
        path = str(PurePosixPath(workdir) / self.source)
        return check_workdir(path, _ARTIFACT_RESERVED, output=True)


class _EnvironmentTable(ResourceTable):
    docker_image: str | None = None
    workdir: str | None = None
    network_mode: NetworkMode | None = None
    allow_internet: StrictBool | None = None
    os: Literal['linux'] = 'linux'

    @property
    def network(self) -> NetworkMode | None:
        """``network_mode``, or what the deprecated ``allow_internet`` maps to."""
        if self.network_mode is not None or self.allow_internet is None:
            return self.network_mode
        return 'public' if self.allow_internet else 'no-network'


class _AgentTable(_Table):
    user: str | int | None = None
    network_mode: NetworkMode | None = None
    timeout_sec: float | None = Field(default=None, gt=0)


class _VerifierTable(_Table):
    timeout_sec: float = Field(default=600, gt=0)
    network_mode: NetworkMode | None = None
    environment: _EnvironmentTable | None = None
    environment_mode: VerifierMode | None = None
    env: dict[str, str] = Field(default_factory=dict)
    collect: tuple[CollectHook, ...] = ()

    @field_validator('env')
    @classmethod
    def checked_env(cls, value: dict[str, str]) -> dict[str, str]:
        """Refuse variables tests/test.sh can't get as written.

        A name must be a shell identifier: ``env`` would read ``-S`` as an option, and
        ``A=B``, a space or an empty name as an odd assignment. ``${VAR}`` values read host
        variables, which never go into a sandbox, and no argument can hold a NUL.
        """
        names = sorted(name for name in value if not _ENV_NAME.fullmatch(name))
        if names:
            raise ValueError(
                '[verifier].env names must be letters, digits and _, not starting with a '
                f'digit: {names}'
            )
        templated = sorted(name for name, text in value.items() if '${' in text)
        if templated:
            raise ValueError(f'[verifier].env reads host variables {templated}; not supported')
        nul = sorted(name for name, text in value.items() if '\0' in text)
        if nul:
            raise ValueError(f'[verifier].env values hold a NUL character: {nul}')
        return value


class _TaskToml(_Table):
    environment: _EnvironmentTable = Field(default_factory=_EnvironmentTable)
    agent: _AgentTable = Field(default_factory=_AgentTable)
    verifier: _VerifierTable = Field(default_factory=_VerifierTable)
    steps: list[dict] | None = None
    artifacts: tuple[HarborArtifact, ...] | None = None

    @property
    def verifier_network(self) -> NetworkMode | None:
        """The tests' network: the [verifier] override, else the verifier's own sandbox's
        baseline, else the task's. None means the task has no network declaration."""
        separate = self.verifier.environment
        return (
            self.verifier.network_mode
            or (separate.network if separate else None)
            or self.environment.network
        )


class HarborTask(BaseModel):
    """A validated Harbor task folder, with its tests and solution read into memory.

    Example:
        >>> task = HarborTask.from_dir(Path('tasks/hello-world'))
        >>> task.docker_image, sorted(task.tests)
        ('ubuntu:24.04', ['test.sh', 'test_outputs.py'])
    """

    # Test and solution files may be binary, so JSON carries them as URL-safe base64 (the
    # alphabet with - and _), and reads them back the same way (see _files_from_json).
    model_config = ConfigDict(frozen=True, ser_json_bytes='base64')

    name: str = Field(min_length=1)
    """The folder's name, unique within its dataset."""

    path: Path
    """The task folder; its ``environment/`` is the image's build context."""

    instruction: str
    """What the agent is asked to do: instruction.md without leading comments."""

    docker_image: str | None = None
    """Prebuilt image to boot; None means build ``environment/Dockerfile``."""

    artifacts: tuple[HarborArtifact, ...] | None = None
    """None transfers the legacy workdir; an explicit empty list transfers nothing."""

    workdir: str | None = None
    """Where the agent works and tests run; None means the image's WORKDIR."""

    agent_timeout_sec: float | None = Field(default=None, gt=0)
    """Seconds the agent may run; None means task.toml sets no limit."""

    verifier_timeout_sec: float = Field(default=600, gt=0)
    """Seconds tests/test.sh may run."""

    resources: SandboxResources = SandboxResources()
    """The agent image's requested CPU count and memory."""

    verifier_resources: SandboxResources = SandboxResources()
    """A separate verifier can request its own allocation."""

    agent_user: str | None = None
    """The agent override, otherwise the image user at launch."""

    agent_allow_internet: bool = True
    """Harbor defaults to public internet unless the task restricts it."""

    verifier_network: NetworkMode = 'public'
    """Network tests/test.sh may use. Harbor's default, public, when the task sets none."""

    verifier_environment_mode: VerifierMode | None = None
    """An explicit shared mode uses a fresh sandbox with the agent's image."""
    verifier_docker_image: str | None = None
    """Prebuilt verifier image; otherwise the grader may build tests/Dockerfile."""
    verifier_workdir: str | None = None
    """Working directory for the verifier when set in its environment table."""

    verifier_env: dict[str, str] = Field(default_factory=dict)
    """Variables task.toml's ``[verifier].env`` gives tests/test.sh, on top of the basics."""

    collect_hooks: tuple[CollectHook, ...] = ()
    """Commands that ``[[verifier.collect]]`` runs in the agent's sandbox once the agent is done."""

    tests: dict[str, bytes]
    """Files under tests/ by relative path, uploaded to /tests only for grading."""

    solution: dict[str, bytes] = Field(default_factory=dict)
    """Files under solution/ by relative path (solve.sh is the reference); may be empty."""

    @field_serializer('path', when_used='json')
    def _path_json(self, path: Path, info: SerializationInfo) -> str | dict[str, str | None] | None:
        """Use the folder path for JSON and build-context hashes for a fingerprint.

        A separate verifier build adds its tests/ context. Prebuilt images are fields
        of their own and a task can move without changing the grade it defines.

        Raises:
            ValueError: If the build context links outside the task folder.
        """
        if not fingerprinting(info):
            return str(path)
        agent = None if self.docker_image else _tree_sha256(self.build_context)
        if (
            self.verifier_docker_image is None
            and self.verifier_environment_mode != 'shared'
            and 'Dockerfile' in self.tests
        ):
            if self.verifier_dockerfile is None:
                raise ValueError('the verifier tests/Dockerfile is unavailable')
            return {'agent': agent, 'verifier': _tree_sha256(self.verifier_build_context)}
        return agent

    @field_validator('verifier_docker_image')
    @classmethod
    def checked_verifier_image(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is not None:
            if not value.strip():
                raise ValueError('verifier docker_image cannot be blank')
            if info.data.get('verifier_environment_mode') == 'shared':
                raise ValueError('shared verifier cannot have a separate docker_image')
        return value

    @field_validator('workdir', 'verifier_workdir')
    @classmethod
    def workdir_is_safe(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is None:
            return None
        return check_workdir(value, HARNESS_PATHS, allow_tmp=info.data.get('artifacts') is not None)

    @model_validator(mode='after')
    def check_artifact_locations(self) -> HarborTask:
        if self.workdir is not None:
            for artifact in self.artifacts or ():
                artifact.resolved_source(self.workdir)
        return self

    @field_validator('tests', 'solution', mode='before')
    @classmethod
    def _files_from_json(cls, value: object, info: ValidationInfo) -> object:
        """Decode files from JSON, where they are URL-safe base64 with padding, as written.

        Only JSON input: from Python a str stays pydantic's default, its UTF-8 bytes, so a
        text script can be passed as a string.

        Raises:
            ValueError: If a file in JSON isn't valid URL-safe base64.
        """
        if info.mode != 'json' or not isinstance(value, dict):
            return value
        return {
            name: base64.b64decode(text, altchars=b'-_', validate=True)
            if isinstance(text, str)
            else text
            for name, text in value.items()
        }

    @field_validator('tests')
    @classmethod
    def has_test_script(cls, value: dict[str, bytes]) -> dict[str, bytes]:
        """Require tests/test.sh, the verifier's entry point."""
        if 'test.sh' not in value:
            raise ValueError('tests/test.sh is missing')
        return value

    @field_validator('solution')
    @classmethod
    def has_solve_script(cls, value: dict[str, bytes]) -> dict[str, bytes]:
        """Require solve.sh in a non-empty solution/."""
        if value and 'solve.sh' not in value:
            raise ValueError('solution/ has no solve.sh')
        return value

    @property
    def shared_workdir(self) -> bool:
        """A shared task without declared outputs needs the agent's final workspace."""
        return not self.artifacts and self.verifier_environment_mode != 'separate'

    def sends_outputs(self, workdir: str) -> bool:
        """Whether the grader gets single outputs, and not the whole of *workdir* in its place."""
        elsewhere = self.verifier_workdir and self.verifier_workdir != workdir
        return self.artifacts is not None or self.has_own_grader or bool(elsewhere)

    def resolved_artifacts(self, workdir: str) -> tuple[tuple[str, tuple[str, ...]], ...] | None:
        """Resolve the transfer roots. A different grader gets an overlay at the original path."""
        if self.artifacts is not None:
            return tuple((a.resolved_source(workdir), a.exclude) for a in self.artifacts)
        if self.sends_outputs(workdir):
            return ((check_workdir(workdir, HARNESS_PATHS), ()),)
        return None

    def takes_from(self, workdir: str) -> bool:
        """Whether files from *workdir* are handed over: all of it, or an output that lies in it or
        holds it."""
        outputs = self.resolved_artifacts(workdir)
        folder = PurePosixPath(workdir)
        sources = [PurePosixPath(source) for source, _ in outputs or ()]
        return outputs is None or any(
            source.is_relative_to(folder) or folder.is_relative_to(source) for source in sources
        )

    @property
    def dockerfile(self) -> Path | None:
        """``environment/Dockerfile`` if the task has one."""
        path = self.path / 'environment' / 'Dockerfile'
        return path if path.is_file() else None

    @property
    def build_context(self) -> Path:
        """``environment/``, resolved, once it is known to stay inside the task folder.

        Raises:
            ValueError: If ``environment/`` is a link, or a link inside it leads outside it.
        """
        return _build_context(self.path)

    @property
    def has_own_grader(self) -> bool:
        """Whether the grader has an image of its own, and not the agent's."""
        return bool(self.verifier_docker_image or self.verifier_dockerfile)

    @property
    def verifier_dockerfile(self) -> Path | None:
        """The separate verifier's Dockerfile, if supplied."""
        path = self.path / 'tests' / 'Dockerfile'
        if self.verifier_environment_mode == 'shared' or 'Dockerfile' not in self.tests:
            return None
        return path if path.is_file() else None

    @property
    def verifier_build_context(self) -> Path:
        """The tests/ build context, checked before it reaches an image builder."""
        return _build_context(self.path, 'tests')

    @classmethod
    def from_dir(cls, path: Path) -> HarborTask:
        """Read and validate the task folder at *path*.

        Raises:
            ValueError: If a required file is missing, task.toml doesn't parse, a field
                is invalid, a file links outside the folder, or the task is multi-step.
        """
        try:
            config = _TaskToml.model_validate(read_config(path))
            instruction = _read(path, 'instruction.md').decode()
            if config.steps or (path / 'steps').is_dir():
                raise ValueError('multi-step tasks are not supported')
            verifier = config.verifier.environment
            if verifier is not None and config.verifier.environment_mode == 'shared':
                raise ValueError(
                    '[verifier].environment_mode=shared conflicts with [verifier.environment]'
                )
            resources = config.environment.resources()
            task = cls(
                name=Path(os.path.abspath(path)).name,  # the folder may be given as `.`
                path=path,
                instruction=_LEADING_COMMENTS.sub('', instruction),
                docker_image=config.environment.docker_image,
                artifacts=config.artifacts,
                workdir=config.environment.workdir,
                agent_timeout_sec=config.agent.timeout_sec,
                verifier_timeout_sec=config.verifier.timeout_sec,
                resources=resources,
                verifier_resources=verifier.resources(resources) if verifier else resources,
                agent_user=None if config.agent.user is None else str(config.agent.user),
                agent_allow_internet=(
                    config.environment.allow_internet is not False
                    and config.environment.network in (None, 'public')
                    and config.agent.network_mode in (None, 'public')
                ),
                verifier_network=config.verifier_network or 'public',
                verifier_environment_mode=config.verifier.environment_mode
                or ('separate' if verifier is not None else None),
                verifier_docker_image=verifier.docker_image if verifier else None,
                verifier_workdir=verifier.workdir if verifier else None,
                verifier_env=config.verifier.env,
                collect_hooks=config.verifier.collect,
                tests=_read_tree(path, 'tests'),
                solution=_read_tree(path, 'solution'),
            )
            context = path / 'environment'
            if context.is_symlink() or context.exists():
                _build_context(path)
            if task.verifier_docker_image is None and task.verifier_dockerfile is not None:
                _build_context(path, 'tests')
            return task
        except (OSError, ValueError) as exc:
            raise ValueError(f'Invalid Harbor task {path}: {exc}') from exc


def _build_context(task_dir: Path, directory: str = 'environment') -> Path:
    """Return a resolved build directory after checking the context boundary.

    A builder sends the whole context to the image and follows a link at its root, so a
    context that is a link, or holds one leading outside it, could copy host files into
    the image.

    Raises:
        ValueError: If the context directory is a link, or a link inside it leads outside it.
    """
    context = task_dir / directory
    if context.is_symlink():
        raise ValueError(f'{directory}/ is a link; it must be a folder in the task')
    real = context.resolve()
    for path in context.rglob('*'):
        if path.is_symlink() and not path.resolve().is_relative_to(real):
            raise ValueError(f'{path.relative_to(task_dir)} links outside {directory}/')
    return real


_HASHED_MODE = 0o7000 | 0o555 | 0o002
"""Mode bits the build-folder hash keeps: setuid, setgid and sticky, read and execute
for everyone, and write for others. Owner and group write are left out: they are what a
machine's umask (022 or 002) changes, and a task's files are owned by root in the image."""


def _tree_sha256(root: Path) -> str:
    """Hash the folder at *root* as a builder sends it: every entry under it by its path
    relative to *root*, its type and mode bits, a file by its content, a link by
    its target (never followed), and a folder, empty or not, by its path and mode alone.
    The mode keeps every bit but owner and group write (see :data:`_HASHED_MODE`), so a
    lost read bit, a world-writable file or a setuid one changes the hash and a different
    umask doesn't. A missing folder hashes as empty."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*')):  # doesn't descend into linked folders
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            content = hashlib.sha256(os.fsencode(os.readlink(path))).hexdigest()
        elif stat.S_ISREG(mode):
            content = file_sha256(path)
        else:
            content = ''
        # A path never holds NUL, and content is empty or 64 hex digits: entries can't run together.
        kept = stat.S_IFMT(mode) | (mode & _HASHED_MODE)
        entry = f'{path.relative_to(root).as_posix()}\0{kept:o}\0{content}\n'
        digest.update(entry.encode('utf-8', 'surrogateescape'))  # any file name hashes
    return digest.hexdigest()


def read_config(task_dir: Path) -> dict[str, Any]:
    """The task.toml in *task_dir*, parsed as written: every key, the ones DeepGym ignores too.

    Raises:
        OSError: If it can't be read.
        ValueError: If it links outside the folder or isn't TOML.
    """
    return tomllib.loads(_read(task_dir, 'task.toml').decode())


def makers_difficulty(task_dir: Path) -> Difficulty | None:
    """What the task.toml in *task_dir* says of the difficulty under ``[metadata]``, where its maker
    may write what they like. None if DeepGym has no such word, or the file cannot be read."""
    try:
        said = read_config(task_dir).get('metadata')
    except (OSError, ValueError):
        return None
    word = said.get('difficulty') if isinstance(said, dict) else None
    return word if word in DIFFICULTIES else None


def _read(task_dir: Path, rel: str) -> bytes:
    """Read *rel* in *task_dir*, refusing a symlink that leads outside the folder.

    A dataset is untrusted: a link to a host file would carry it into a sandbox or a prompt.
    """
    refuse_link_outside(task_dir, rel)
    return (task_dir / rel).read_bytes()


def _read_tree(task_dir: Path, rel: str) -> dict[str, bytes]:
    """Read every file under *task_dir*/*rel* by path relative to it (empty if absent)."""
    root = task_dir / rel
    return {
        path.relative_to(root).as_posix(): _read(task_dir, path.relative_to(task_dir).as_posix())
        for path in sorted(root.rglob('*'))
        if path.is_file()
    }
