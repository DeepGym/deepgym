"""Environment registry -- load environments by name from the built-in library."""

from __future__ import annotations

import contextlib
import functools
import importlib.resources
import json
import logging
import os
import re
import shlex
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path, PurePosixPath
from string import Template

from deepgym.case_text import some
from deepgym.computer_use import ComputerUseEnvironment
from deepgym.exceptions import DeepGymError
from deepgym.file_writing import take_lock, write_atomically
from deepgym.folder_links import refuse_link_outside
from deepgym.json_reading import read_json
from deepgym.models import (
    DIFFICULTIES,
    REFERENCE_ACTIONS,
    REFERENCE_FILES,
    Action,
    Environment,
    MultiTurnEnvironment,
    is_control,
)
from deepgym.text_reading import read_text
from deepgym.verifier_template import split_future_imports

logger = logging.getLogger(__name__)

_SPECIAL_ENV_FACTORIES = {
    'swebench_pro': 'SWEBenchProEnvironment',
    'terminal_bench_2': 'TerminalBenchEnvironment',
}

_TYPE_SUITES = frozenset({'coding', 'computer-use', 'tool-use'})

# Large benchmarks that are NOT shipped with the wheel.
_BENCHMARK_NAMES = frozenset(
    {
        'bigcodebench',
        'humaneval',
        'humaneval_plus',
        'mbpp',
        'mbpp_plus',
    }
)


def _get_builtin_envs_path() -> Path:
    """Get path to built-in environments shipped with the package."""
    return Path(importlib.resources.files('deepgym')) / 'envs'


def _get_cache_dir() -> Path:
    """Get cache directory for downloaded benchmarks."""
    cache = Path.home() / '.deepgym' / 'environments'
    if not cache.is_dir():
        cache.mkdir(parents=True, exist_ok=True)
    return cache


def _registry_files() -> list[Path]:
    """Every registry.json: the library's, then the DeepGym folder's own, then those below it in
    path order."""
    library, root = _get_builtin_envs_path(), _get_cache_dir()
    cached = [Path(folder, 'registry.json') for folder in _searched_folders(str(root))]
    files = [
        library / 'registry.json',
        *sorted(library.glob('*/registry.json')),
        *sorted(cached, key=lambda path: (path.parent != root, path)),
    ]
    # Not a folder of that name, nor a link that leads nowhere.
    return [path for path in files if os.path.isfile(path)]


def _searched_folders(folder: str) -> Iterator[str]:
    """*folder* and each folder below it where a registry is looked for. A link, as every
    registered gym is, and a gym's folder (:func:`_is_gyms_own`) are none of them: in a copied
    benchmark the gyms hold nearly all the folders there are."""
    yield folder
    try:
        with os.scandir(folder) as entries:
            below = sorted(entry.path for entry in entries if entry.is_dir(follow_symlinks=False))
    except OSError:  # the user may not open it, or it is gone by now
        return
    for path in below:
        if not _is_gyms_own(path):
            yield from _searched_folders(path)


_GYM_FILES = (
    ('task.md', 'verifier.py'),
    ('task.md', 'test_patch.diff'),
    ('task.toml', 'instruction.md', 'tests/test.sh'),
)
"""The files that make a folder a gym, by what grades it: a verifier, a test patch, or Harbor's
tests. None loads without them (:func:`_load_env_from_dir`)."""


def _is_gyms_own(folder: str) -> bool:
    """Whether *folder* is one gym's: it holds a gym's files (:data:`_GYM_FILES`), and any
    registry.json beside them is a file of the gym, JSON that says where no gym is. One that
    is no JSON may be a set's, so the folder is searched, and the error names the file."""
    if not any(all(os.path.isfile(f'{folder}/{name}') for name in files) for files in _GYM_FILES):
        return False
    path = f'{folder}/registry.json'
    try:
        return not (os.path.isfile(path) and any(map(_has_path, _registry_entries(Path(path)))))
    except DeepGymError as exc:
        return isinstance(exc.__cause__, KeyError)  # it is JSON, but no registry


def _has_path(entry: dict) -> bool:
    """Whether registry *entry* says where its gym is, as one must to load."""
    return isinstance(path := entry.get('path'), str) and path != ''


def _listed(path: Path) -> list[dict]:
    """The entries of the registry.json at *path*, as written: in a list, or in one under
    ``environments``. None when there is no such file, or none any more: its gyms went with it.

    Raises:
        DeepGymError: If it does not read. A person sees the text as it is, on a page or in a
            terminal: it names the file, what is wrong with it and what to do.
    """
    try:
        data = read_json(path.read_text(encoding='utf-8'))
        listed = data.get('environments') if isinstance(data, dict) else data
        if not isinstance(listed, list):
            raise KeyError('environments')
        return [entry for entry in listed if isinstance(entry, dict)]
    except FileNotFoundError:
        return []
    except (OSError, ValueError, KeyError) as exc:
        match exc:
            case OSError():
                why = f"can't be read: {exc.strerror}"
            case KeyError():
                why = 'holds no list of environments'
            case _:
                why = f'is not valid JSON: {exc}'
        raise DeepGymError(
            f'The registry {path} {why}. Repair it, or move it out of the DeepGym folder and '
            'register or import its gyms again, then reload the page or rerun the command.'
        ) from exc


def _registry_entries(path: Path) -> list[dict]:
    """The entries of the registry.json at *path* (see :func:`_listed`). One that names no
    benchmark is of the one its folder is named after, but in the DeepGym folder's own registry."""
    entries = _listed(path)
    if path.parent != _get_cache_dir():
        benchmark = path.parent.name.lower()
        for entry in entries:
            entry.setdefault('benchmark', benchmark)
    return entries


def _read_registry() -> list[dict]:
    """Read and return the registry.json entries.

    Returns:
        List of environment metadata dicts from the registry.

    Raises:
        DeepGymError: If registry.json cannot be read or parsed.
    """
    files = _registry_files()
    if not files:
        raise DeepGymError('Registry not found. Checked built-in package and cache dir.')
    return [entry for path in files for entry in _registry_entries(path)]


def list_environments() -> list[dict]:
    """List all available environments from the registry.

    Returns:
        List of environment metadata dicts with keys: id, name, path,
        difficulty, domain, family, tags.
    """
    return _read_registry()


def is_example(entry: dict) -> bool:
    """Whether registry *entry* is a bundled starter example (``"example": true``).

    The examples stay in the library for tests. The UI never lists them, and
    ``deepgym list`` lists them only with ``--examples``.
    """
    return entry.get('example') is True


def is_linked(entry: dict) -> bool:
    """Whether registry *entry* is a gym folder registered where it is: linked into the
    DeepGym folder by ``deepgym register`` or a Harbor import (:func:`register_benchmark`).
    A gym that ships with the library is not, nor is a benchmark an import script copied
    into the DeepGym folder."""
    name, _, folder = entry_label(entry).partition('/')
    # One folder name, whatever it holds: a Harbor import keeps the names its task folders
    # have, spaces too, so they need not be ids `deepgym register --remove` can take.
    one_folder = folder not in ('', '.', '..') and PurePosixPath(folder).name == folder
    return _plain(name) and one_folder and (_get_cache_dir() / name / folder).is_symlink()


def examples_among(targets: Iterable[str]) -> frozenset[str]:
    """Those of *targets* that are a bundled starter example (:func:`is_example`), matched
    as :func:`entries_among` matches them."""
    return frozenset(
        target for target, entry in entries_among(targets).items() if is_example(entry)
    )


def entries_among(targets: Iterable[str]) -> dict[str, dict]:
    """The registry entry each of *targets* stands for; a target none stands for is left out.

    A target is an environment name, or the absolute path of a folder, as the QA report of a
    folder records it. Each is matched by its folder: a name by the folder it loads, as
    :func:`environment_dir` finds it, so an entry's id, its folder name and its path all
    match; a folder path by that folder. A gym of your own in a folder named as a registered
    one, registered or not, is not that one. A folder two entries load stands for the first,
    so a library gym stays itself when its folder is registered again. A folder no entry
    loads that holds a copy of a starter example stands for that example: a copy keeps the
    example's metadata.json, whose id is the example's, though its folder name and its
    other files may differ. The registry is read once, for every target.
    """
    registry = _Registry(_readable_registry())
    folders = {
        target: folder
        for target in set(targets)
        if (folder := _folder_of(target, registry)) is not None
    }
    loaded = _first_entries(registry, set(folders.values()))
    examples = {entry['id']: entry for entry in registry.entries if is_example(entry)}
    return {
        target: entry
        for target, folder in folders.items()
        if (entry := loaded.get(folder) or _copied_example(folder, examples)) is not None
    }


def _first_entries(registry: _Registry, folders: set[Path]) -> dict[Path, dict]:
    """The first entry of *registry* that loads each of *folders*, resolved ones; a folder
    none loads is left out. Entries are looked up only until each folder has one, and only one
    whose folder is among them is resolved: that asks the disk about every folder above it."""
    wanted = {folder: found for folder in folders if (found := _folder_id(folder)) is not None}
    ids = set(wanted.values())
    first: dict[Path, dict] = {}
    for entry in registry.entries:
        if first.keys() >= wanted.keys():
            break
        found = _find_env_dir(entry['path'], registry.places)
        if found is not None and _folder_id(found) in ids:
            first.setdefault(found.resolve(), entry)
    return first


def _folder_id(folder: Path) -> tuple[int, int] | None:
    """*folder* as :func:`_file_id` gives it; None when it is not there."""
    try:
        return _file_id(folder)
    except OSError:
        return None


def _copied_example(folder: Path, examples: Mapping[str, dict]) -> dict | None:
    """The one of starter *examples*, by id, that *folder* holds a copy of: the example whose
    id its metadata.json gives. None when it gives none of theirs or can't be read."""
    try:
        found = _read_metadata(folder / 'metadata.json').get('id')
    except (OSError, ValueError):
        return None
    return examples.get(found) if isinstance(found, str) else None


def _folder_of(target: str, registry: _Registry) -> Path | None:
    """The folder *target* stands for (see :func:`entries_among`), resolved; None for a name
    that loads no folder: one built in code, or one *registry* does not load."""
    if Path(target).is_absolute():
        return Path(target).resolve()
    try:
        found = _resolve(target, registry)
    except ValueError:  # a path, or a name that loads no gym or several
        return None
    return None if found is None else found[0].resolve()


_NESTED_SUBDIRS = ('computer_use', 'tool_use', 'multi_turn')


class _Places:
    """The folders environments are looked for in, worked out once for every name."""

    def __init__(self) -> None:
        self.library = _get_builtin_envs_path()
        self.cache = _get_cache_dir()

    @functools.cached_property
    def benchmarks(self) -> list[str]:
        """The folders in the cache, by name: each a benchmark's."""
        # os.path.isdir: Path.is_dir raises for a link into a folder the user may not enter.
        return [str(folder) for folder in sorted(self.cache.glob('*')) if os.path.isdir(folder)]


def _find_env_dir(name: str, places: _Places | None = None) -> Path | None:
    """Locate an environment directory by name.

    Search order:
        1. Built-in envs shipped with the package (src/deepgym/envs/), then the cache
           (~/.deepgym/environments/)
        2. Nested subdirectories of the built-in envs (computer_use/, tool_use/, multi_turn/)
        3. Each benchmark's folder in the cache

    Args:
        name: Environment directory name (e.g. 'signup_form', 'oss_python_fixes/range_equality').
        places: Where to look, for a caller with many names; worked out here when not given.

    Returns:
        Path to the environment directory, or None if not found.
    """
    spots = _spots(name.replace('\\', '/'), places or _Places())
    found = next(filter(os.path.isdir, spots), None)
    return None if found is None else Path(found)


def _spots(name: str, places: _Places) -> Iterator[str]:
    """Where environment *name* may be, in the order to look (see :func:`_find_env_dir`). Text,
    not paths: a page asks about hundreds of names, and a Path costs more than the disk does."""
    library, cache = str(places.library), str(places.cache)
    parts = PurePosixPath(name).parts
    below = bool(name) and not name.startswith('/') and '..' not in parts
    yield os.path.join(library, name)
    if below:
        yield os.path.join(cache, name)
        if parts[:1] == ('environments',):
            yield os.path.join(places.library.parent, name)
            yield os.path.join(places.cache.parent, name)
            yield os.path.join(cache, *parts[1:])
    for subdir in _NESTED_SUBDIRS:
        yield os.path.join(library, subdir, name)
    if not below:
        yield os.path.join(cache, name)
    # One level down in the cache, in each benchmark's folder.
    for nested in dict.fromkeys((name, name.replace('/', '_'))):
        for benchmark in places.benchmarks:
            yield os.path.join(benchmark, nested)


def _name_tokens(name: str) -> set[str]:
    """Generate normalized lookup tokens for an environment name.

    No basename token: 'other_benchmark/signup_form' must not match plain 'signup_form'.
    """
    normalized = name.replace('\\', '/').strip()
    tokens = {normalized, normalized.lower()}
    if '/' in normalized:
        safe = normalized.replace('/', '_')
        tokens.update({safe, safe.lower()})
    return {token for token in tokens if token}


def _entry_tokens(entry: dict) -> set[str]:
    """Generate normalized lookup tokens for a registry entry."""
    tokens: set[str] = set()
    path_value = str(entry.get('path', '')).strip()
    if path_value:
        path_obj = Path(path_value)
        tokens.update(_name_tokens(path_value))
        tokens.update(_name_tokens(path_obj.name))
        if path_value.startswith('environments/'):
            tokens.update(_name_tokens('/'.join(path_obj.parts[1:])))
    for key in ('id', 'name', 'benchmark'):
        raw = entry.get(key)
        if raw:
            tokens.update(_name_tokens(str(raw)))
    return tokens


_LEFT_OUT = dict.fromkeys(
    _entry_tokens({'path': 'environments/mbpp/MBPP_367'}),
    "MBPP_367 is left out of the import of MBPP: its tests set attributes on the answer's objects, "
    "which a verifier can't do, so a right answer would fail.",
)
"""What to say of a problem that an import script leaves out, by each token of its name."""


def left_out(name: str) -> str | None:
    """Why the import of its benchmark leaves environment *name* out; None if it does not."""
    return next((_LEFT_OUT[token] for token in _name_tokens(name) if token in _LEFT_OUT), None)


def entry_label(entry: dict) -> str:
    """Registry path without the 'environments/' prefix, e.g. 'humaneval_plus/HumanEval_0'."""
    return str(entry.get('path', '')).removeprefix('environments/')


def _entry_keys(entry: dict) -> set[str]:
    """Fully qualified names that pick exactly this entry (slash/underscore-insensitive)."""
    names = {str(entry.get('path', '')), entry_label(entry)}
    if entry.get('benchmark') and entry.get('id'):
        names.add(f'{entry["benchmark"]}/{entry["id"]}')
    return {name.replace('/', '_').lower() for name in names if name}


class _Registry:
    """Registry *entries*, with what finds one by name worked out once for every name. One
    without a path (:func:`_has_path`) loads nothing, so it is left out."""

    def __init__(self, entries: list[dict]) -> None:
        self.entries = entries = list(filter(_has_path, entries))
        self.places = _Places()
        self.benchmark_names = _BENCHMARK_NAMES | {
            str(entry.get('benchmark', '')).lower() for entry in entries
        }
        self._by_token: dict[str, list[int]] = {}
        for at, entry in enumerate(entries):
            for token in _entry_tokens(entry):
                self._by_token.setdefault(token, []).append(at)

    def matches(self, name: str) -> list[dict]:
        """The entries that share a lookup token with *name*, in registry order."""
        found = {at for token in _name_tokens(name) for at in self._by_token.get(token, ())}
        return [self.entries[at] for at in sorted(found)]


def _benchmark_entries(registry: list[dict], benchmark_name: str) -> list[dict]:
    """Return registry entries belonging to a benchmark alias."""
    result = [
        entry
        for entry in registry
        if str(entry.get('benchmark', '')).lower() == benchmark_name
        or f'/{benchmark_name}/' in f'/{str(entry.get("path", "")).lower()}/'
    ]
    return sorted(result, key=lambda entry: str(entry.get('path', '')))


def set_entries(name: str) -> list[dict]:
    """The registry entries of the set *name*, in registry order; none if it names no set.

    The set is the environments whose benchmark is *name* (``envs`` for the built-ins, or a
    ``deepgym register --as`` name) or, if none is, those in the folder *name*, such as
    ``oss_python_fixes``. Both match without regard to case.

    Raises:
        DeepGymError: If a registry.json does not read and may list some of the set, or all of
            it: *name* is a set without that one, or a folder that is no gym's.
    """
    lowered = name.lower()

    def members(registry: list[dict]) -> list[dict]:
        return [e for e in registry if str(e.get('benchmark', '')).lower() == lowered] or [
            e for e in registry if entry_label(e).lower().startswith(f'{lowered}/')
        ]

    try:
        return members(_read_registry())
    except DeepGymError:
        folder = _find_env_dir(name)
        if members(_readable_registry()) or (folder and not _is_gyms_own(str(folder))):
            raise
        return []


_MULTI_TURN_SPEC_FILES = frozenset(
    {
        'task.md',
        'verifier.py',
        'metadata.json',
        'setup.sh',
        REFERENCE_ACTIONS,
        'approval.json',
        'frozen.sha256',
        *REFERENCE_FILES,
    }
)
"""Files of a multi-turn env folder that are its definition or its QA evidence: they never
reach the agent's work directory."""

_COMPUTER_USE_SPEC_FILES = _MULTI_TURN_SPEC_FILES | {'variants.json'}
"""The same for a computer-use folder, whose variants.json holds each variant's values."""


IGNORED_NAMES = frozenset({'__pycache__', '.git', '.DS_Store'})
"""File and directory names that are never part of an environment folder."""


def _walk_files(root: Path) -> Iterator[str]:
    """Yield the POSIX path below *root* of each file under it, skipping :data:`IGNORED_NAMES`."""
    for path in sorted(root.rglob('*')):
        rel = path.relative_to(root)
        if path.is_file() and not IGNORED_NAMES.intersection(rel.parts):
            yield rel.as_posix()


def _read_files(root: Path) -> dict[str, str | bytes]:
    """Map every file under *root* (skipping :data:`IGNORED_NAMES`) to its contents: its
    text, or its bytes, unchanged, if it is not UTF-8 text or holds a NUL byte (a binary
    file whose bytes happen to decode would lose its carriage returns as text).

    Raises:
        ValueError: If a file links outside *root*: whatever it points at would be
            staged into the session as the env's own file.
    """
    files: dict[str, str | bytes] = {}
    for rel in _walk_files(root):
        refuse_link_outside(root, rel)
        path = root / rel
        data = path.read_bytes()
        try:
            content = data if b'\0' in data else path.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            content = data
        files[rel] = content
    return files


def _agent_files(
    root: Path, kept: set[tuple[int, int]], prefix: str = ''
) -> dict[str, str | bytes]:
    """The files under *root* (see :func:`_read_files`) but those *kept* from the agent (see
    :func:`_kept_from_agent`), each under *prefix* and its path below *root*."""
    return {
        f'{prefix}{rel}': content
        for rel, content in _read_files(root).items()
        if _file_id(root / rel) not in kept
    }


def _read_json(path: Path) -> object:
    """Parse *path*, a JSON file in an environment folder.

    Raises:
        ValueError: Naming the file, if it is not JSON or is nested too deep to read.
        OSError: If the file cannot be read.
    """
    try:
        return read_json(path.read_text(encoding='utf-8'))
    except ValueError as exc:
        raise ValueError(f'{path} is not valid JSON: {exc}') from exc


def _read_metadata(path: Path) -> dict:
    """Read the metadata.json at *path*, refusing a shape no loader here can use.

    Only the shape is checked, so a registered environment with keys of its own still
    loads; ``deepgym check`` holds a folder to all of :class:`~deepgym.models.EnvMetadata`.

    Raises:
        ValueError: Naming the file, if it is not a JSON object, or its ``support_files``
            or ``prompt_files`` is not a list of strings.
        OSError: If the file cannot be read.
    """
    metadata = _read_json(path)
    if not isinstance(metadata, dict):
        raise ValueError(f'{path} must be a JSON object')
    for key in ('support_files', 'prompt_files'):
        listed = metadata.get(key, [])
        if not isinstance(listed, list) or not all(isinstance(rel, str) for rel in listed):
            raise ValueError(f'{path}: {key} must be a list of strings')
    return metadata


def parse_actions(text: str, variant: int = 0) -> list[Action]:
    """Parse *text*, a scripted episode in the form of reference_actions.json.

    A computer-use env keeps one per variant: a list of episodes in variants.json order.

    Raises:
        ValueError: If *text* isn't a JSON list of actions (or of episodes), is nested too
            deep to read, or has no episode for *variant*.
    """
    data = read_json(text)
    if isinstance(data, list) and data and all(isinstance(item, list) for item in data):
        if not 0 <= variant < len(data):
            raise ValueError(f'no episode for variant {variant}')
        data = data[variant]
    if not isinstance(data, list):
        raise ValueError('expected a JSON list of actions')
    actions = [Action.model_validate(item) for item in data]
    for action in actions:
        action.check_path()
    return actions


def actions_text(actions: Iterable[Action]) -> str:
    """*actions* in the form of reference_actions.json, as :func:`parse_actions` reads them."""
    return json.dumps([action.model_dump(exclude_defaults=True) for action in actions]) + '\n'


def _read_reference_actions(env_dir: Path, variant: int = 0) -> list[Action] | None:
    """Return the scripted reference episode in *env_dir*, or None if it has none.

    Raises:
        ValueError: If the file doesn't parse (see :func:`parse_actions`).
    """
    path = env_dir / REFERENCE_ACTIONS
    if not path.is_file():
        return None
    try:
        return parse_actions(read_text(path), variant)
    except ValueError as exc:
        raise ValueError(f'{REFERENCE_ACTIONS}: {exc}') from exc


_SESSION_SETTINGS = (
    'difficulty',
    'domain',
    'tags',
    'max_steps',
    'timeout_per_step',
    'image',
    'snapshot',
    'allowed_actions',
    'tools',
    'root_tool_settle',
)
"""metadata.json keys a multi-turn or computer-use env takes as they are. The folder is
trusted configuration, so its tools' credentials and root commands are too."""


def _load_computer_use_env(env_dir: Path, metadata: dict, variant: int) -> ComputerUseEnvironment:
    """Build a ComputerUseEnvironment from task.md, verifier.py, setup.sh, and app files.

    Every other file in the directory but its QA controls, plus the sibling ``_shared/``
    runtime files, is written into the session work directory before setup runs. The
    verifier gets ``_checks.py`` and the variant's ``PARAMS`` prepended rather than
    importing anything from disk, so nothing the agent can reach is executed at scoring
    time. ``$name`` placeholders in task.md are filled from the same params.

    Raises:
        ValueError: If variants.json is not a list of JSON objects, *variant* is out of
            range, or a file links outside its folder: ``_checks.py`` outside the folder
            that holds *env_dir*.
    """
    variants_path = env_dir / 'variants.json'
    variants = _read_json(variants_path) if variants_path.exists() else [{}]
    if not isinstance(variants, list) or not all(isinstance(item, dict) for item in variants):
        raise ValueError(f'{variants_path} must be a list of JSON objects')
    if not 0 <= variant < len(variants):
        raise ValueError(f'{env_dir.name} has {len(variants)} variants, got variant={variant}')
    params = variants[variant]
    kept = _kept_from_agent(env_dir, _COMPUTER_USE_SPEC_FILES)
    beside = env_dir.parent
    if not os.path.lexists(beside / '_checks.py'):  # a registered gym's folder is a link
        beside = env_dir.resolve().parent
    files = _agent_files(beside / '_shared', kept, '_shared/') | _agent_files(env_dir, kept)
    refuse_link_outside(beside, '_checks.py')
    setup_path = env_dir / 'setup.sh'
    return ComputerUseEnvironment(
        name=env_dir.name,
        task=Template(read_text(env_dir / 'task.md')).substitute(params),
        final_verifier_code=(beside / '_checks.py').read_text(encoding='utf-8')
        + f'\n\nPARAMS = {params!r}\n\n'
        + read_text(env_dir / 'verifier.py'),
        setup_script=read_text(setup_path) if setup_path.exists() else '',
        files=files,
        reference_actions=_read_reference_actions(env_dir, variant),
        **{key: metadata[key] for key in _SESSION_SETTINGS if key in metadata},
    )


def _load_multi_turn_env(env_dir: Path, settings: dict) -> MultiTurnEnvironment:
    """Build a MultiTurnEnvironment from task.md, verifier.py, setup.sh and starting files.

    Every other file (minus support files and QA controls) is written into the session
    work directory before setup runs. The final verifier runs inline in that directory,
    where the agent could rewrite anything it imported, so support files are prepended to
    it instead, with every part's ``from __future__`` imports hoisted to the top.
    """
    support = read_support_files(env_dir, settings.get('support_files', []))
    verifier = read_text(env_dir / 'verifier.py')
    parts = [split_future_imports(source) for source in [*support.values(), verifier]]
    kept = _kept_from_agent(env_dir, _MULTI_TURN_SPEC_FILES) | {
        _file_id(env_dir / rel)
        for _, rel in support_file_paths(env_dir, settings.get('support_files', []))
    }
    setup_path = env_dir / 'setup.sh'
    return MultiTurnEnvironment(
        name=env_dir.name,
        task=read_text(env_dir / 'task.md'),
        files=_agent_files(env_dir, kept),
        setup_script=read_text(setup_path) if setup_path.exists() else '',
        final_verifier_code=''.join(future for future, _ in parts)
        + '\n\n'.join(rest for _, rest in parts),
        reference_actions=_read_reference_actions(env_dir),
        **{key: settings[key] for key in _SESSION_SETTINGS if key in settings},
    )


def _control_paths(env_dir: Path) -> list[Path]:
    """Every path in or as ``controls/`` (in any case) of *env_dir*; a link is not entered."""
    return [
        path
        for top in env_dir.iterdir()
        if is_control(top.name)
        for path in ([top] if top.is_symlink() else [top, *top.rglob('*')])
    ]


def _refuse_linked_controls(env_dir: Path) -> None:
    """Refuse a link in or as ``controls/``: controls are right answers, and a link could
    hand one to the agent under another name (or loop).

    Raises:
        ValueError: Naming the link.
    """
    paths = _control_paths(env_dir)
    links = [path.relative_to(env_dir).as_posix() for path in paths if path.is_symlink()]
    if links:
        raise ValueError(f'{", ".join(links)} is a link; controls must be plain files')


def _file_id(path: Path) -> tuple[int, int]:
    """The file *path* leads to, as (device, inode): the same value through a link, a hard
    link and, on a disk that ignores case, a name in any case."""
    stat = path.stat()
    return stat.st_dev, stat.st_ino


def _kept_from_agent(env_dir: Path, kept_out: frozenset[str]) -> set[tuple[int, int]]:
    """The files of *env_dir* that never reach the agent, by :func:`_file_id`: those
    *kept_out* names, the folder's own definition and QA files, and every QA control. A file
    of the folder that is one of them, under any name, stays out too: a link to a must_pass
    control or a reference solution is a right answer."""
    paths = [env_dir / name for name in kept_out] + _control_paths(env_dir)
    return {_file_id(path) for path in paths if path.is_file()}


def load_environment_dir(env_dir: Path) -> Environment | MultiTurnEnvironment:
    """Load the environment in folder *env_dir*, registered or not.

    Raises:
        ValueError: If *env_dir* isn't a directory or required files are missing.
    """
    if not env_dir.is_dir():
        raise ValueError(f'{env_dir} is not a directory')
    return _load_env_from_dir(env_dir)


def read_task_prompt(env_dir: Path, metadata: dict | None = None) -> str:
    """Read task.md and append only its declared learner-visible checkout files."""
    # Prompts can include byte-exact source records with their original line endings.
    task = read_text(env_dir / 'task.md', newline='')
    if metadata is None:
        path = env_dir / 'metadata.json'
        metadata = _read_metadata(path) if path.is_file() else {}
    prompt_files = metadata.get('prompt_files', [])
    if not prompt_files:
        return task
    # A prompt file may be listed by itself or sit under a listed folder.
    listed = {rel for _, rel in support_file_paths(env_dir, metadata.get('support_files', []))}
    for rel in prompt_files:
        path = env_dir.resolve() / rel
        plain = Path(rel).is_relative_to('repo') and path == path.resolve()
        if plain and not path.exists():
            raise _missing(env_dir, 'prompt_files', rel)
        if not plain or rel not in listed or not path.is_file():
            raise ValueError(f'prompt file {rel!r} must be a plain support file under repo/')
        source = read_text(path, newline='')
        task += f'\n### {rel}\n\n````\n{source}\n````\n'
    return task


def harbor_tasks_in(folder: Path, *, by_name: bool = True) -> str:
    """How to use the Harbor tasks in *folder*, for a person who named the folder of them all and
    not one of them; empty if there are none. *by_name*: where a registered name can be given."""
    names = sorted(toml.parent.name for toml in folder.glob('*/task.toml'))
    if not names:
        return ''
    first = shlex.quote(str(folder / names[0]))
    if len(names) == 1:
        return f'. It holds a Harbor task: {first}'
    one = f'. It holds {len(names)} Harbor tasks: name one, such as {first}'
    if not by_name:
        return one
    return (
        f'{one}, or give them a name with deepgym harbor import {shlex.quote(str(folder))} '
        f'--register NAME, and use NAME, or NAME/{shlex.quote(names[0])} for one'
    )


def refuse_no_gym(folder: Path) -> None:
    """Refuse a *folder* with nothing of a gym in it, as where a person stands in the wrong one. One
    that has a part of a gym is a gym that is not finished: its checks say what it lacks.

    Raises:
        UnknownEnvironmentError: It says what was looked for, and what is there.
    """
    if any((folder / name).exists() for name in ('task.md', 'task.toml')):
        return
    said = f'{folder.resolve()} is no gym: it has no task.md, nor the task.toml of a Harbor task'
    if tasks := harbor_tasks_in(folder):
        raise UnknownEnvironmentError(said + tasks)
    if any((folder / name).exists() for name in ('verifier.py', 'metadata.json')):
        return
    places = ('*/task.md', 'envs/*/task.md')  # A build leaves its gym under envs/.
    if gyms := sorted(task.parent for place in places for task in folder.glob(place)):
        named = 'a gym:' if len(gyms) == 1 else f'{len(gyms)} gyms: name one, such as'
        said += f'. It holds {named} {shlex.quote(str(gyms[0]))}'
    else:
        # What is hidden comes last: a person knows a project by its other names.
        found = sorted(folder.iterdir(), key=lambda path: (path.name.startswith('.'), path.name))
        names = [path.name + '/' * path.is_dir() for path in found]
        said += f'. It holds {some(names)}' if names else '. It is empty'
    raise UnknownEnvironmentError(said)


def _load_env_from_dir(
    env_dir: Path, metadata: dict | None = None, variant: int = 0
) -> Environment | MultiTurnEnvironment:
    """Build an Environment from an environment directory.

    Args:
        env_dir: Path to the environment directory: task.md and verifier.py, or a Harbor
            task folder (task.toml).
        metadata: Optional registry metadata dict to populate difficulty/domain/tags.

    Returns:
        Configured Environment ready for dg.run().

    Raises:
        ValueError: If required files are missing, or one of the folder's files cannot be
            used. An UnknownEnvironmentError if it is no gym (see :func:`refuse_no_gym`).
    """
    refuse_no_gym(env_dir)
    _refuse_linked_controls(env_dir)
    if (env_dir / 'task.toml').is_file():
        if variant:
            raise ValueError(f'{env_dir.name} is a Harbor task; it has no variants')
        from deepgym.harbor import HarborEnvironment

        return HarborEnvironment.from_dir(env_dir)
    # The files a single-turn env reads by name; a multi-turn env's files are all checked
    # as _read_files reads them.
    for name in ('task.md', 'verifier.py', 'metadata.json', 'test_patch.diff', *REFERENCE_FILES):
        refuse_link_outside(env_dir, name)
    task_path = env_dir / 'task.md'
    verifier_path = env_dir / 'verifier.py'
    metadata_path = env_dir / 'metadata.json'

    if not task_path.exists():
        raise ValueError(f'task.md not found in {env_dir}')
    test_patch_path = env_dir / 'test_patch.diff'
    if test_patch_path.exists():
        return _load_repo_patch_env(env_dir, test_patch_path, metadata)
    if not verifier_path.exists():
        raise ValueError(f'verifier.py not found in {env_dir}')
    for path in (verifier_path, *(env_dir / name for name in REFERENCE_FILES)):
        if path.exists():
            read_text(path)  # refused here if it is no text, and not in the middle of a run

    # Merge metadata from file if no registry metadata provided.
    if metadata is None and metadata_path.exists():
        metadata = _read_metadata(metadata_path)

    stated: dict[str, str] = {}  # the difficulty, if the metadata gives one
    domain = 'coding'
    tags: list[str] = []
    env_type = 'coding'

    if metadata is not None:
        if 'difficulty' in metadata:
            stated['difficulty'] = metadata['difficulty']
        domain = metadata.get('domain', domain)
        tags = metadata.get('tags', tags)
        env_type = metadata.get('type', env_type)

    if env_type == 'computer-use':
        file_metadata = _read_metadata(metadata_path)
        return _load_computer_use_env(env_dir, {**file_metadata, **(metadata or {})}, variant)
    if variant:
        raise ValueError(f'{env_dir.name} has no variants; only computer-use envs do')

    file_metadata = _read_metadata(metadata_path) if metadata_path.exists() else {}
    settings = {**file_metadata, **(metadata or {})}
    if env_type == 'multi-turn':
        return _load_multi_turn_env(env_dir, settings)
    env = Environment(
        name=env_dir.name,
        task=read_task_prompt(env_dir, file_metadata),
        type=env_type,
        verifier_path=verifier_path,
        domain=domain,
        tags=tags,
        support_files=read_support_files(env_dir, settings.get('support_files', [])),
        **stated,
        **{
            key: settings[key]
            for key in ('language', 'verifier_mode', 'timeout', 'case_timeout', 'image')
            if key in settings
        },
    )
    # read_task_prompt validates that these snapshots are plain, declared support files
    # under repo/. The verifier stages them by basename and loads the original Python paths.
    for rel in file_metadata.get('prompt_files', []):
        if rel.endswith('.py.txt') and Path(rel).name in env.support_files:
            logical = Path(rel).relative_to('repo').with_suffix('').as_posix()
            env._patch_sources[logical] = Path(rel).name
    return env


_REPO_PATCH_KEYS = ('repo_dir', 'test_command', 'timeout', 'image', 'difficulty', 'domain', 'tags')


def _load_repo_patch_env(
    env_dir: Path, test_patch_path: Path, metadata: dict | None
) -> Environment:
    """Build a RepoPatchEnvironment from task.md, test_patch.diff and metadata.json.

    The repo and its test command live in the image the metadata names; see
    :class:`~deepgym.benchmark_envs.RepoPatchEnvironment`.
    """
    from deepgym.benchmark_envs import RepoPatchEnvironment

    file_metadata = _read_metadata(env_dir / 'metadata.json')
    settings = {**file_metadata, **(metadata or {})}
    return RepoPatchEnvironment(
        name=env_dir.name,
        task=read_text(env_dir / 'task.md'),
        # Bytes, not text mode: a patch to a CRLF file must keep its \r characters.
        test_patch=test_patch_path.read_bytes().decode('utf-8'),
        **{key: settings[key] for key in _REPO_PATCH_KEYS if key in settings},
    )


def listed_support_files(metadata: object) -> list[str]:
    """The ``support_files`` that a metadata.json with *metadata* lists, as far as they are names:
    ``deepgym check`` says what is wrong with anything else."""
    listed = metadata.get('support_files') if isinstance(metadata, dict) else None
    return [name for name in listed if isinstance(name, str)] if isinstance(listed, list) else []


def support_file_paths(env_dir: Path, entries: list[str]) -> list[tuple[str, str]]:
    """Expand metadata.json ``support_files`` *entries* to a (place, path) pair per file.

    *place* is where the file goes next to the verifier; *path* is where it is, relative to
    *env_dir*. An entry that names a file is placed by its base name. An entry that names a
    folder stands for every file under it (as :func:`_walk_files` finds them), each placed
    at its path below that folder, so files of one name in different folders stay apart.
    """
    pairs = []
    for entry in entries:
        if (env_dir / entry).is_dir():
            pairs += [
                (rel, PurePosixPath(entry, rel).as_posix()) for rel in _walk_files(env_dir / entry)
            ]
        else:
            pairs.append(((env_dir / entry).resolve().name, entry))
    return pairs


def verifiers_files(env_dir: Path) -> set[str]:
    """The places of the support files of *env_dir* that its verifier brings along for itself: all
    but those under ``repo/``, which are of the repository that a gym is made from."""
    metadata = env_dir / 'metadata.json'
    entries = _read_metadata(metadata).get('support_files', []) if metadata.is_file() else []
    pairs = support_file_paths(env_dir, entries)
    return {place for place, path in pairs if PurePosixPath(path).parts[:1] != ('repo',)}


def _missing(env_dir: Path, key: str, rel: str) -> ValueError:
    """The error over *rel*, which metadata.json lists under *key* and *env_dir* does not have."""
    kind = key.removesuffix('s').replace('_', ' ')
    return ValueError(
        f'{kind} {rel!r} for {env_dir.name} is missing: add it, or take it out of {key} in '
        'metadata.json'
    )


def read_support_files(env_dir: Path, paths: list[str]) -> dict[str, str]:
    """Load the support files listed in metadata, keyed by their place next to the verifier.

    Paths are relative to the env directory and may point at shared code
    elsewhere in the same environments root (e.g. ``../_shared/scoring.py``).
    :func:`support_file_paths` gives each file its place.

    Raises:
        ValueError: If a file is outside the environments root, two take one place, or
            one is not UTF-8 text.
    """
    roots = [_get_builtin_envs_path().resolve(), _get_cache_dir().resolve()]
    root = next((r for r in roots if env_dir.resolve().is_relative_to(r)), env_dir.resolve())
    files: dict[str, str] = {}
    for place, rel in support_file_paths(env_dir, paths):
        path = (env_dir / rel).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f'support file {rel!r} for {env_dir.name} is not a file under {root}')
        if not path.is_file():
            raise _missing(env_dir, 'support_files', rel)
        if place in files:
            raise ValueError(
                f'two support files for {env_dir.name} are named {place!r}; list their folder '
                'instead, so each file keeps its path below it'
            )
        try:
            files[place] = path.read_text(encoding='utf-8')
        except UnicodeDecodeError as exc:
            raise ValueError(
                f'support file {rel!r} for {env_dir.name} is not UTF-8 text; list the text '
                'files the verifier needs one by one, or keep other files out of the folder'
            ) from exc
    return files


def load_environment(name: str, variant: int = 0) -> Environment | MultiTurnEnvironment:
    """Load an environment by name from the built-in library.

    Search order: registry.json entries, then built-in envs, then cache.

    Args:
        name: Registered environment name (e.g. 'oss_python_fixes/range_equality', 'local/my_gym'),
              not a path: no leading '/' or '.', and no '..' part.
        variant: Which parameter set of a computer-use env to load (see the
            'variants' count in list_environments()). Other envs only have 0.

    Returns:
        Configured Environment ready for dg.run().

    Raises:
        ValueError: If environment not found or name looks like a path.
    """
    found = _resolve(name)
    if found is None:
        from deepgym.benchmark_envs import SWEBenchProEnvironment, TerminalBenchEnvironment

        factory_map = {
            'swebench_pro': SWEBenchProEnvironment,
            'terminal_bench_2': TerminalBenchEnvironment,
        }
        return factory_map[name]()
    env_dir, entry = found
    return _load_env_from_dir(env_dir, metadata=entry, variant=variant)


class UnknownEnvironmentError(ValueError):
    """Raised for a name the registry does not hold, a path or a name no environment has, and for a
    folder that is no gym: there is nothing to judge."""


def environment_dir(name: str) -> Path | None:
    """The folder registered environment *name* loads from; None for one built in code.

    Raises:
        UnknownEnvironmentError: If *name* is a path, or no registered environment has it.
        ValueError: If the registry knows *name* but will not load it: it is not loadable,
            or it fits several environments.
    """
    found = _resolve(name)
    return found[0] if found else None


def registered_entry(name: str) -> dict | None:
    """Find the registry entry of the environment *name* loads.

    The loader reaches some registered folders without their entry, by a path such as
    ``computer_use/signup_form``. The entry registered for that folder is its entry too.

    Args:
        name: A name :func:`load_environment` takes.

    Returns:
        The entry; None for an environment no entry names, and for one built in code.

    Raises:
        UnknownEnvironmentError: As :func:`environment_dir`.
        ValueError: As :func:`environment_dir`.
    """
    found = _resolve(name)
    if found is None:
        return None
    env_dir, entry = found
    if entry is not None:
        return entry
    folder = env_dir.resolve()
    for candidate in _read_registry():
        path = str(candidate.get('path', ''))
        if Path(path).name != env_dir.name:
            continue
        registered = _find_env_dir(path)
        if registered is not None and registered.resolve() == folder:
            return candidate
    return None


def _readable_registry() -> list[dict]:
    """The registry entries but those of a registry.json that does not read: a gym of that one is
    found by its folder alone."""
    entries: list[dict] = []
    for path in _registry_files():
        with contextlib.suppress(DeepGymError):
            entries += _registry_entries(path)
    return entries


def _resolve(name: str, registry: _Registry | None = None) -> tuple[Path, dict | None] | None:
    """Find registered environment *name*: its folder and registry entry, or None for one
    built in code (``_SPECIAL_ENV_FACTORIES``). Raises as :func:`environment_dir`. *registry*
    is the one to look in, read here when not given."""
    normalized_name = name.replace('\\', '/')

    # Reject paths that escape the registry namespace.
    if (
        normalized_name.startswith('.')
        or normalized_name.startswith('/')
        or '..' in Path(normalized_name).parts
    ):
        raise UnknownEnvironmentError(
            f'Invalid environment name {name!r}. '
            'Use a registered name like "oss_python_fixes/range_equality", not a path.'
        )

    if name in _SPECIAL_ENV_FACTORIES:
        return None

    # 1. Check registry.json for a matching path.
    if registry is None:
        registry = _Registry(_readable_registry())

    benchmark_name = normalized_name.lower()
    if benchmark_name in registry.benchmark_names:
        benchmark_entries = _benchmark_entries(registry.entries, benchmark_name)
        if benchmark_entries:
            entry = benchmark_entries[0]
            env_dir = _find_env_dir(entry['path'], registry.places)
            if env_dir is not None:
                return env_dir, entry

    # Benchmarks share task ids (humaneval vs humaneval_plus both have HumanEval_0),
    # so a fully qualified name beats loose token matches, and a name that still
    # fits several environments is an error rather than a silent first pick.
    matches = registry.matches(normalized_name)
    qualified = normalized_name.replace('/', '_').lower()
    exact = [entry for entry in matches if qualified in _entry_keys(entry)]
    candidates: dict[Path, tuple[Path, dict]] = {}
    for entry in exact or matches:
        env_dir = _find_env_dir(entry['path'], registry.places)
        if env_dir is not None:
            candidates.setdefault(env_dir.resolve(), (env_dir, entry))
    if len(candidates) > 1:
        options = sorted(entry_label(entry) for _, entry in candidates.values())
        raise ValueError(f'Environment name {name!r} is ambiguous; use one of: {options}')
    if candidates:
        return next(iter(candidates.values()))

    # 2. Direct directory lookup across all sources.
    env_dir = _find_env_dir(normalized_name, registry.places)
    if env_dir is not None:
        return env_dir, None

    # No list of the registered names here: the text is printed and sent as an HTTP error as
    # it is, and every imported benchmark makes that list longer. The hint names the command
    # because it works wherever this text shows; the API server has no route that lists them.
    raise UnknownEnvironmentError(
        left_out(name)
        or f"Environment '{name}' not found. Run deepgym list to see the registered names."
    )


def suite_entries(suite_name: str) -> list[dict]:
    """Return the registry entries in a suite, preserving qualified names and order."""
    registry = _read_registry()

    if suite_name == 'all':
        entries = registry
    elif suite_name in DIFFICULTIES:
        entries = [e for e in registry if e.get('difficulty', 'unmeasured') == suite_name]
    elif suite_name in _TYPE_SUITES:
        entries = [e for e in registry if e.get('type', 'coding') == suite_name]
    else:
        # Treat as family name.
        entries = [e for e in registry if e.get('family') == suite_name]

    if suite_name != 'computer-use':
        entries = [e for e in entries if e.get('type') != 'computer-use']

    if not entries:
        families = sorted({e.get('family', '') for e in registry if e.get('family')})
        raise ValueError(
            f"No environments match suite '{suite_name}'. "
            f'Valid suites: {", ".join(DIFFICULTIES)}, coding, computer-use, tool-use, all, '
            f'or families: {families}'
        )

    return entries


def load_suite(suite_name: str) -> list[Environment | MultiTurnEnvironment]:
    """Load a suite of environments by difficulty, type, family, or 'all'.

    Computer-use environments need an agent rather than a single output, so
    they only appear in the 'computer-use' suite.

    Args:
        suite_name: One of 'easy', 'medium', 'hard', 'unmeasured' (difficulty filter),
                    'coding', 'computer-use', 'tool-use' (type filter),
                    'all' (everything), or a family name like 'array-string'.

    Returns:
        List of Environment objects matching the suite criteria.

    Raises:
        ValueError: If no environments match the suite criteria.
    """
    environments: list[Environment | MultiTurnEnvironment] = []
    for entry in suite_entries(suite_name):
        env_dir = _find_env_dir(entry['path'])
        if env_dir is not None:
            environments.append(_load_env_from_dir(env_dir, metadata=entry))
        else:
            logger.warning('Environment directory not found: %s (skipped)', entry['path'])

    return environments


def entry_fields(env: Environment | MultiTurnEnvironment) -> dict[str, object]:
    """The fields of *env* that its registry entry gives: ``deepgym register`` copies them into
    the entry, and they stand in for one for an environment no entry lists. A difficulty that its
    maker did not state is not among them, for its default is nobody's word."""
    fields = {'name', 'type', 'difficulty', 'domain', 'tags'}
    unstated = {'difficulty'} - env.model_fields_set
    return env.model_dump(include=fields - unstated)


def register_benchmark(
    name: str,
    env_dirs: Sequence[Path],
    metadata: Mapping[str, object] | Sequence[Mapping[str, object]],
    *,
    replace: bool = True,
) -> Path:
    """Make each of *env_dirs* loadable as ``<name>/<folder name>``.

    Each folder is resolved first, so ``.`` or a link already in the cache names the folder
    it is, and then linked, not copied, into ``<cache>/<name>/``, which gets a registry.json
    listing them with *metadata*: one mapping for every folder, or one per folder.
    Registering *name* again replaces its links; with *replace* false these are added to
    them, each in place of one of the same folder name, and no other link goes, listed or
    not (:func:`unlisted_folders`): it may be all that says where a gym is.

    Returns:
        The registry.json path.

    Raises:
        ValueError: If *name* isn't a plain folder name; with *replace* false, if a new folder's
            name isn't one either (its id is typed in a shell and stands in an address), or
            differs from one there in letter case alone and the file system ignores that; if
            two folders have one name; or if that folder in the cache holds anything but
            links and a registry.json (another benchmark, say). Nothing is changed then.
        DeepGymError: With *replace* false, if the registry.json there does not read; it is
            named, and nothing is changed.
        OSError: If that file can't be written. It stays, and so do the links of all it lists.
    """
    folders = [env_dir.resolve() for env_dir in env_dirs]
    key = _name_key()
    added: dict[str, Path] = {}
    for folder in folders:
        if (first := added.setdefault(key(folder.name), folder)) is not folder:
            raise ValueError(
                f'Two folders have one name, {first} and {folder}; register them under '
                'different names'
            )
    each = metadata if isinstance(metadata, Sequence) else [metadata] * len(folders)
    with _one_at_a_time():
        root = _benchmark_root(name)
        registry = root / 'registry.json'
        links = {key(link.name): link for link in root.glob('*') if link.is_symlink()}
        links.pop(key(registry.name), None)
        if not replace:
            _check_added(name, added, links)
        listed = [] if replace else _listed(registry)
        entries = [entry for entry in listed if key(str(entry['id'])) not in added]
        root.mkdir(exist_ok=True)
        for (at, folder), fields in zip(added.items(), each, strict=True):
            if at not in links:
                (root / folder.name).symlink_to(folder, target_is_directory=True)
            entries.append({'id': folder.name, 'path': f'{name}/{folder.name}', **fields})
        write_registry(registry, {'environments': entries})
        # Only now does a link that was there move or go: had the write failed, the old file
        # would list a gym that has none, or that is another folder's by now.
        for at, folder in added.items():
            old = links.pop(at, None)
            if old and old.readlink() != folder:
                old.unlink()
                (root / folder.name).symlink_to(folder, target_is_directory=True)
        if replace:
            for old in links.values():
                old.unlink()
    return registry


def _check_added(name: str, added: Mapping[str, Path], links: Mapping[str, Path]) -> None:
    """Refuse a folder of *added* that benchmark *name*, which has *links*, can't take. Both are
    by :func:`_name_key`. A replaced benchmark (a Harbor import) is replaced whole, so its task
    folders keep any name they had, and so does one that is linked already.

    Raises:
        ValueError: As :func:`register_benchmark` does.
    """
    for at, folder in added.items():
        if at not in links and not _plain(folder.name):
            raise ValueError(
                f'Folder name {folder.name!r} has more than letters, digits, _ . and -'
            )
        if at in links and links[at].name != folder.name:
            there = links[at].name
            raise ValueError(
                f'{name} has {there}, and {folder.name} is the same name to this file system. '
                'Register it under another benchmark with --as NAME, or take the other out first: '
                f'deepgym register --remove {shlex.quote(f"{name}/{there}")}'
            )


def _name_key() -> Callable[[str], str]:
    """What makes two names one in the DeepGym folder: the name itself, or, where the file system
    ignores letter case and how a letter is composed, as a Mac's mostly does, all but these."""
    cache = _get_cache_dir()
    if not cache.with_name(cache.name.upper()).exists():
        return str
    return lambda name: unicodedata.normalize('NFD', name).casefold()


def unlisted_folders(name: str) -> list[Path]:
    """The gym folders that benchmark *name* links and its registry.json does not list: their
    entries went with a file that was moved away, say. Registering them lists them again."""
    root = _get_cache_dir() / name
    with _one_at_a_time():
        listed = {entry['id'] for entry in _listed(root / 'registry.json')}
        links = [link for link in root.glob('*') if link.name not in listed]  # none if it is gone
    # os.path's isdir: a gym in a folder the user may not enter is none that can be registered.
    return sorted(link.resolve() for link in links if os.path.isdir(link))


def unregister_environment(env_id: str) -> None:
    """Take environment *env_id*, ``<benchmark>/<folder name>``, out of the benchmark that
    :func:`register_benchmark` linked it into. Its folder is left as it is, and a benchmark
    left with no environment goes too.

    Raises:
        ValueError: If no benchmark links an environment by that id.
        DeepGymError: If the benchmark's registry.json does not read; it is named, and nothing
            is changed.
        OSError: If that file can't be written; nothing is changed.
    """
    name, _, folder = env_id.partition('/')
    root = _get_cache_dir() / name
    registry = root / 'registry.json'
    with _one_at_a_time():
        # By the names the links have: a file system may find `ledger` under `LEDGER` too.
        links = {link.name for link in root.glob('*') if link.is_symlink()} - {registry.name}
        if not _plain(name) or folder not in links or not registry.is_file():
            raise ValueError(
                f'No environment {env_id!r} was registered. deepgym list shows the ids.'
            )
        entries = [entry for entry in _listed(registry) if entry['id'] != folder]
        if entries:
            write_registry(registry, {'environments': entries})
        else:
            registry.unlink()
        (root / folder).unlink()  # only now: a gym the file still lists must keep its link
        if not any(root.iterdir()):
            root.rmdir()


@contextlib.contextmanager
def _one_at_a_time() -> Iterator[None]:
    """Let one command at a time read, change and write a benchmark; another waits here until that
    one is done, or killed. Nothing slow belongs in here, such as looking at a gym's folder. The
    lock is on the DeepGym folder: a benchmark's own goes with its last gym, and a command that
    waited for it would hold a folder that is gone."""
    with contextlib.ExitStack() as after:
        with contextlib.suppress(OSError):  # Windows and some network drives can't lock a folder
            folder = os.open(_get_cache_dir(), os.O_RDONLY)
            after.callback(os.close, folder)
            take_lock(folder)
        yield


def _benchmark_root(name: str) -> Path:
    """Return the cache folder of benchmark *name*, which links and a registry.json alone fill,
    and what a command killed in :func:`write_registry` left beside it.

    Raises:
        ValueError: If *name* isn't a plain folder name, or that folder holds anything else.
    """
    if not _plain(name):
        raise ValueError(f'Benchmark name {name!r} must be a plain folder name')
    root = _get_cache_dir() / name
    if root.is_dir() and any(
        not path.is_symlink()
        and 'registry.json' not in path.name
        and path.name not in IGNORED_NAMES
        for path in root.iterdir()
    ):
        raise ValueError(f'{root} already holds another benchmark; pick another name')
    return root


def _plain(name: str) -> bool:
    """Whether *name* is a folder name and no more: no separator, not `.` or `..`."""
    return re.fullmatch(r'[\w.-]+', name) is not None and name not in ('.', '..')


def write_registry(path: Path, listed: dict[str, list[dict]] | list[dict]) -> None:
    """Write *listed* as the registry.json at *path*, in one step: a crash or a full disk leaves
    the file that was there, and no reader sees half of one. A link stays, and the file it leads
    to is written. A file keeps its mode, and a new one is as readable as its folder.

    Raises:
        OSError: If it can't be written, as a read-only one. It is left as it was.
    """
    target = Path(os.path.realpath(path))
    if target.exists():
        with target.open('r+') as old:  # fails for a read-only file, as replacing it would not
            mode = os.fstat(old.fileno()).st_mode & 0o7777
    else:
        mode = target.parent.stat().st_mode & 0o666
    write_atomically(target, json.dumps(listed, indent=2) + '\n', mode=mode)


def download_benchmark(name: str) -> Path:
    """Download a benchmark dataset. Currently not supported -- use import scripts instead.

    Args:
        name: Benchmark name.

    Returns:
        Path to the cached benchmark directory (if already present).

    Raises:
        ValueError: If benchmark name is not recognized or download is unavailable.
    """
    if name not in _BENCHMARK_NAMES:
        raise ValueError(f"Unknown benchmark '{name}'. Available: {sorted(_BENCHMARK_NAMES)}")

    cache = _get_cache_dir() / name
    if cache.is_dir():
        logger.info('Benchmark %r already cached at %s', name, cache)
        return cache

    raise ValueError(
        f'Automatic download for {name!r} is not yet available. '
        f'Use the import scripts instead: python scripts/import_{name}.py'
    )
