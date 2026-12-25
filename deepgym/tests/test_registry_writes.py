"""A registry.json is replaced whole or left alone, whichever command or script writes it."""

import contextlib
import importlib
import json
import os
import resource
import stat
import subprocess
import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from deepgym import registry
from deepgym.file_writing import write_atomically

SCRIPTS = Path(__file__).parent.parent / 'scripts'

Write = Callable[[Path], object]

each_write = pytest.mark.parametrize(
    ('write', 'then_listed'),
    [
        pytest.param(
            lambda gyms: registry.register_benchmark('local', [gyms / 'c'], {}, replace=False),
            ['a', 'b', 'c'],
            id='register',
        ),
        pytest.param(
            lambda gyms: registry.unregister_environment('local/b'), ['a'], id='register --remove'
        ),
        pytest.param(
            lambda gyms: registry.register_benchmark('local', [gyms / 'c'], {}),
            ['c'],
            id='harbor import',
        ),
    ],
)


@pytest.fixture
def listed(registry_cache: Path, tmp_path: Path) -> Path:
    """The registry.json of the benchmark ``local``, which has the gyms a and b."""
    for name in 'abc':
        (tmp_path / name).mkdir()
    return registry.register_benchmark('local', [tmp_path / 'a', tmp_path / 'b'], {})


def _ids(path: Path) -> list[str]:
    return [entry['id'] for entry in json.loads(path.read_text())['environments']]


def _links(folder: Path) -> list[str]:
    """The gyms *folder* links, by name."""
    return sorted(path.name for path in folder.iterdir() if path.is_dir())


def _files(folder: Path) -> list[str]:
    return [path.name for path in folder.iterdir() if not path.is_dir()]


@contextlib.contextmanager
def _full_disk(listed: Path) -> Iterator[None]:
    """Stop every write at a file's 50th byte."""
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (50, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))


@contextlib.contextmanager
def _read_only(listed: Path) -> Iterator[None]:
    listed.chmod(0o444)
    yield
    listed.chmod(0o644)


@pytest.mark.parametrize(
    'failure',
    [
        _full_disk,
        pytest.param(
            _read_only,
            marks=pytest.mark.skipif(os.geteuid() == 0, reason='root writes any file'),
        ),
    ],
)
@each_write
def test_a_write_that_fails_leaves_the_file_and_the_links_it_lists_and_can_be_repeated(
    listed: Path,
    tmp_path: Path,
    write: Write,
    then_listed: list[str],
    failure: Callable[[Path], contextlib.AbstractContextManager[None]],
) -> None:
    before = listed.read_bytes()

    with failure(listed), pytest.raises(OSError):
        write(tmp_path)

    assert listed.read_bytes() == before
    assert {'a', 'b'} <= set(_links(listed.parent))
    assert _files(listed.parent) == ['registry.json']
    write(tmp_path)
    assert _ids(listed) == _links(listed.parent) == then_listed


def test_a_link_moves_to_another_folder_only_once_its_gym_is_listed(
    listed: Path, tmp_path: Path
) -> None:
    link, other = listed.parent / 'a', tmp_path / 'other' / 'a'
    other.mkdir(parents=True)
    before = link.lstat()

    with _full_disk(listed), pytest.raises(OSError):
        registry.register_benchmark('local', [other], {}, replace=False)
    registry.register_benchmark('local', [tmp_path / 'a'], {}, replace=False)
    assert (link.readlink(), link.lstat().st_ino) == (tmp_path / 'a', before.st_ino)  # untouched

    registry.register_benchmark('local', [other], {}, replace=False)
    assert (link.readlink(), sorted(_ids(listed))) == (other, ['a', 'b'])


@each_write
def test_whoever_reads_the_file_meanwhile_reads_the_old_one_whole(
    listed: Path, tmp_path: Path, write: Write, then_listed: list[str]
) -> None:
    before = listed.read_text()

    with listed.open() as reader:
        write(tmp_path)
        assert reader.read() == before

    assert _ids(listed) == then_listed


@each_write
def test_a_link_stays_a_link_and_the_file_it_leads_to_is_written(
    listed: Path, tmp_path: Path, write: Write, then_listed: list[str]
) -> None:
    (tmp_path / 'notes').mkdir()
    target = listed.rename(tmp_path / 'notes' / 'gyms.json')
    listed.symlink_to(target)

    write(tmp_path)

    assert listed.is_symlink()
    assert _ids(target) == then_listed
    assert _files(target.parent) == ['gyms.json']


@each_write
def test_the_file_keeps_its_mode(
    listed: Path, tmp_path: Path, write: Write, then_listed: list[str]
) -> None:
    listed.chmod(0o640)

    write(tmp_path)

    assert (_ids(listed), stat.S_IMODE(listed.stat().st_mode)) == (then_listed, 0o640)


def test_a_new_registry_has_the_mode_of_any_new_file_and_a_report_stays_private(
    registry_cache: Path, tmp_path: Path
) -> None:
    report = tmp_path / 'report.json'
    before = os.umask(0o027)
    try:
        new = registry.register_benchmark('local', [], {})
        write_atomically(report, '{}\n')
    finally:
        os.umask(before)

    assert [stat.S_IMODE(path.stat().st_mode) for path in (new, report)] == [0o640, 0o600]
    assert new.read_text() == '{\n  "environments": []\n}\n'


def test_a_gym_folder_called_registry_json_does_not_take_the_place_of_the_registry(
    listed: Path, tmp_path: Path
) -> None:
    before = listed.read_bytes()
    (tmp_path / 'registry.json').mkdir()

    with pytest.raises(FileExistsError):
        registry.register_benchmark('local', [tmp_path / 'registry.json'], {}, replace=False)

    assert listed.read_bytes() == before


KILLED = """
import os, sys
from pathlib import Path
from deepgym import registry

registry._get_cache_dir = lambda: Path(sys.argv[1])
os.replace = lambda *files: os._exit(9)  # all is written, and nothing in its place yet
registry.register_benchmark('local', [Path(sys.argv[2])], {}, replace=False)
"""


def test_a_command_killed_while_it_writes_locks_no_benchmark(
    listed: Path, registry_cache: Path, tmp_path: Path
) -> None:
    before = listed.read_bytes()

    killed = [sys.executable, '-c', KILLED, str(registry_cache), str(tmp_path / 'c')]
    assert subprocess.run(killed).returncode == 9

    assert listed.read_bytes() == before
    assert len(_files(listed.parent)) == 2  # the one it was writing is still there
    registry.register_benchmark('local', [tmp_path / 'c'], {}, replace=False)
    assert _ids(listed) == ['a', 'b', 'c']
    for name in 'abc':
        registry.unregister_environment(f'local/{name}')
    assert not listed.exists()


IMPORTED = {
    'import_bigcodebench': ['bigcodebench'],
    'import_evalplus': ['humaneval_plus', 'mbpp_plus'],
    'import_humaneval': ['humaneval'],
    'import_mbpp': ['mbpp'],
    'import_mimo_rl': ['mimo_code'],
    'import_osworld': ['osworld'],
}
"""The benchmarks each import script writes a registry.json for."""


@pytest.mark.parametrize('script', sorted(path.stem for path in SCRIPTS.glob('import_*.py')))
def test_an_import_script_replaces_its_registry_whole_too(
    script: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nothing = types.SimpleNamespace(
        load_dataset=lambda *args, **options: [],
        hf_hub_download=lambda *args, **options: os.devnull,
        get_human_eval_plus=dict,
        get_mbpp_plus=dict,
    )
    for name in ('datasets', 'huggingface_hub', 'evalplus.data'):
        monkeypatch.setitem(sys.modules, name, nothing)
    monkeypatch.syspath_prepend(SCRIPTS)
    module = importlib.import_module(script)
    monkeypatch.setattr(module, 'TASKS', (), raising=False)
    monkeypatch.setattr(module, 'download_first', lambda *args, **options: b'', raising=False)
    monkeypatch.setattr(sys, 'argv', [script])
    monkeypatch.setenv('HOME', str(tmp_path))
    written = [
        tmp_path / '.deepgym/environments' / name / 'registry.json' for name in IMPORTED[script]
    ]
    for path in written:
        path.parent.mkdir(parents=True)
        path.write_text('an earlier import')

    with contextlib.ExitStack() as readers:
        old = [readers.enter_context(path.open()) for path in written]
        with contextlib.suppress(IndexError):  # MiMo's ends by naming the image of its first task
            module.main()
        assert [reader.read() for reader in old] == ['an earlier import' for _ in old]

    assert [path.read_text() for path in written] == ['[]\n' for _ in written]
