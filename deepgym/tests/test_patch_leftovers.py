"""A build or a test run leaves files behind, and an agent's patch brings them along. They are left
out of the patch and named in the output, so a right fix scores 1.0 with them too.

Each patch here is written by git itself.
"""

from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym import DeepGym, RunResult
from deepgym.benchmark_envs import SWEBenchProEnvironment
from tests.test_patch_tampering import _FIX, _env, _git, _runner

_DATA = bytes(range(256)) * 8
_LEFT_OUT = 'Left out of the patch, as binary, compiled or installed: '


def _write(name: str, data: bytes = _DATA) -> Callable[[Path], None]:
    def write(repo: Path) -> None:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_bytes(data)

    return write


def _rename(repo: Path) -> None:
    (repo / 'logo.png').unlink()
    (repo / 'brand.png').write_bytes(_DATA + b'more')


class _Task:
    """A repo with a bug and a binary file, graded as an image-based repo task or as one of
    SWE-bench Pro."""

    def __init__(self, tmp_path: Path, dg: DeepGym, benchmark: bool = False) -> None:
        self.env, self.dg, self.benchmark = _env(tmp_path), dg, benchmark
        self.repo = Path(self.env.repo_dir)
        _write('logo.png')(self.repo)
        _git(self.repo, 'add', '-A')
        _git(self.repo, 'commit', '-qm', 'a logo')

    def patch(self, *edits: Callable[[Path], None], flags: tuple[str, ...] = ()) -> str:
        for edit in edits:
            edit(self.repo)
        _git(self.repo, 'add', '-A')
        diff = _git(self.repo, 'diff', '--cached', *flags)
        _git(self.repo, 'reset', '--hard', '-q')
        return diff

    def run(self, patch: str) -> RunResult:
        if not self.benchmark:
            return self.dg.run(self.env, patch)
        row = {
            'instance_id': 'left-1',
            'repo': 'fixture/calc',
            'repo_source': str(self.repo),
            'base_commit': _git(self.repo, 'rev-parse', 'HEAD').strip(),
            'test_patch': self.env.test_patch,
            'test_commands': [self.env.test_command.partition(' && ')[2]],
        }
        return self.dg.run(SWEBenchProEnvironment(), patch, task=row)


@pytest.fixture(params=[False, True], ids=['repo-task', 'swe-bench-pro'])
def either_task(request: pytest.FixtureRequest, tmp_path: Path, sandbox_dg: DeepGym) -> _Task:
    return _Task(tmp_path, sandbox_dg, request.param)


@pytest.fixture
def repo_task(tmp_path: Path, sandbox_dg: DeepGym) -> _Task:
    return _Task(tmp_path, sandbox_dg)


_fix = _write('calc.py', _FIX['calc.py'].encode())

_BINARY = [
    pytest.param(_write('left.db'), 'left.db', id='new'),
    pytest.param(_write('logo.png', _DATA[::-1]), 'logo.png', id='changed'),
    pytest.param(lambda repo: (repo / 'logo.png').unlink(), 'logo.png', id='deleted'),
    pytest.param(_rename, 'brand.png', id='renamed'),
    pytest.param(_write('my shots/a b.png'), 'my shots/a b.png', id='spaces'),
    pytest.param(_write('über.db'), r'\303\274ber.db', id='umlaut'),
]


@pytest.mark.parametrize(('leave', 'name'), _BINARY)
def test_a_binary_file_that_git_only_names_spoils_no_fix(
    either_task: _Task, leave: Callable[[Path], None], name: str
) -> None:
    result = either_task.run(either_task.patch(_fix, leave))

    assert (result.score, result.error_type) == (1.0, None), result.output
    assert result.output.endswith(f'\n{_LEFT_OUT}{name}')


@pytest.mark.parametrize(('change', 'name'), _BINARY)
def test_a_binary_file_that_a_patch_holds_is_part_of_the_fix(
    repo_task: _Task, change: Callable[[Path], None], name: str
) -> None:
    result = repo_task.run(repo_task.patch(_fix, change, flags=('--binary',)))

    assert (result.score, _LEFT_OUT in result.output) == (1.0, False), result.output
    assert _git(repo_task.repo, 'status', '--porcelain').count('\n') > 2  # calc.py and its test


@pytest.mark.parametrize(('leave', 'name'), _BINARY)
def test_swe_bench_pro_takes_no_binary_file(
    tmp_path: Path, sandbox_dg: DeepGym, leave: Callable[[Path], None], name: str
) -> None:
    task = _Task(tmp_path, sandbox_dg, benchmark=True)

    result = task.run(task.patch(_fix, leave, flags=('--binary',)))

    assert (result.score, result.error_type) == (1.0, None), result.output
    assert result.output.endswith(f'\n{_LEFT_OUT}{name}')


def test_swe_bench_pro_takes_none_with_the_lines_of_a_text_file(
    tmp_path: Path, sandbox_dg: DeepGym
) -> None:
    task = _Task(tmp_path, sandbox_dg, benchmark=True)
    git, line, data = task.patch(_fix, _write('left.db'), flags=('--binary',)).partition('GIT b')

    result = task.run(f'{git}--- /dev/null\n+++ b/left.db\n{line}{data}')

    assert (result.score, result.error_type) == (1.0, None), result.output
    assert result.output.endswith(f'\n{_LEFT_OUT}left.db')


@pytest.mark.parametrize(
    'flags',
    [(), ('--binary',), ('--src-prefix=i/', '--dst-prefix=w/')],
    ids=['plain', 'binary', 'other-prefixes'],
)
@pytest.mark.parametrize(
    'name',
    ['lib/__pycache__/calc.f-12.nbc', 'lib/old.pyc', 'tests/helper.so', 'tests/a/Tool.class'],
)
def test_a_compiled_file_is_left_out(either_task: _Task, name: str, flags: tuple[str, ...]) -> None:
    result = either_task.run(either_task.patch(_fix, _write(name), flags=flags))

    assert (result.score, result.error_type) == (1.0, None), result.output
    assert result.output.endswith(f'\n{_LEFT_OUT}{name}')


def _link_installed(repo: Path) -> None:
    (repo / 'node_modules').symlink_to('/usr/lib/node_modules')


def _move_to_installed(repo: Path) -> None:
    (repo / 'node_modules').mkdir()
    (repo / 'logo.png').rename(repo / 'node_modules/logo.png')


@pytest.mark.parametrize(
    ('install', 'name'),
    [
        (_write('node_modules/left/a.js', b'exports.a = 1\n'), 'node_modules/left/a.js'),
        (_write('web/node_modules/.lock.json', b'{}\n'), 'web/node_modules/.lock.json'),
        (_link_installed, 'node_modules'),
        (_move_to_installed, 'node_modules/logo.png'),
        (_write('calc.egg-info/PKG-INFO', b'Name: calc\n'), 'calc.egg-info/PKG-INFO'),
        (_write('src/Calc.egg-info/SOURCES.txt', b'calc.py\n'), 'src/Calc.egg-info/SOURCES.txt'),
    ],
)
def test_what_an_install_made_is_left_out(
    either_task: _Task, install: Callable[[Path], None], name: str
) -> None:
    result = either_task.run(either_task.patch(_fix, install))

    assert (result.score, result.error_type) == (1.0, None), result.output
    assert result.output.endswith(f'\n{_LEFT_OUT}{name}')


@pytest.mark.parametrize(
    'name',
    [
        'lib/helper.so',
        'lib/tool.jar',
        'tests/a',
        'tests/shot.png',
        'lib/node_modules.js',
        'lib/calc.egg-info.txt',
    ],
)
def test_a_fix_may_bring_other_files(repo_task: _Task, name: str) -> None:
    result = repo_task.run(repo_task.patch(_fix, _write(name), flags=('--binary',)))

    assert (result.score, _LEFT_OUT in result.output) == (1.0, False), result.output
    assert (repo_task.repo / name).read_bytes() == _DATA


@pytest.mark.parametrize('flags', [(), ('--binary',)], ids=['plain', 'binary'])
def test_a_patch_of_leftovers_alone_is_no_patch(either_task: _Task, flags: tuple[str, ...]) -> None:
    result = either_task.run(either_task.patch(_write('__pycache__/calc.pyc'), flags=flags))

    assert (result.score, result.error_type, result.has_verdict) == (0.0, 'invalid_patch', True)
    assert result.output.endswith(f'\n{_LEFT_OUT}__pycache__/calc.pyc')


def test_of_many_files_a_few_are_named(either_task: _Task) -> None:
    names = [f'{"made/" * 20}{n}.db' for n in range(8)]

    result = either_task.run(either_task.patch(_fix, *map(_write, names)))

    assert result.score == 1.0, result.output
    assert result.output.endswith(f'\n{_LEFT_OUT}{", ".join(names[:5])} and 3 more')


def test_a_wrong_fix_beside_a_leftover_still_scores_0(either_task: _Task) -> None:
    wrong = _write('calc.py', b'def add(a, b):\n    return a * b\n')

    result = either_task.run(either_task.patch(wrong, _write('left.db')))

    assert (result.score, result.error_type, result.has_verdict) == (0.0, None, True)


def test_git_deletes_a_file_by_its_full_id_but_brings_none(repo_task: _Task) -> None:
    patch = repo_task.patch(
        _fix,
        lambda repo: (repo / 'logo.png').unlink(),
        _write('left.db', _DATA[::-1]),
        flags=('--full-index',),
    )

    result = repo_task.run(patch)

    assert result.output == f'Patch applies cleanly; 1/1 test commands passed.\n{_LEFT_OUT}left.db'
    assert not (repo_task.repo / 'logo.png').exists()


def test_a_compiled_file_may_move_out_of_a_test_folder(repo_task: _Task) -> None:
    _write('tests/tool.jar')(repo_task.repo)
    _git(repo_task.repo, 'add', '-A')
    _git(repo_task.repo, 'commit', '-qm', 'a tool')

    def move(repo: Path) -> None:
        (repo / 'tests/tool.jar').rename(repo / 'tool.jar')

    result = repo_task.run(repo_task.patch(_fix, move))

    assert (result.score, result.error_type) == (1.0, None), result.output
    assert result.output.endswith(f'\n{_LEFT_OUT}tool.jar')


@pytest.mark.parametrize(
    ('data', 'flags'),
    [(_DATA, ()), (_DATA, ('--binary',)), (b'text\n', ())],
    ids=['plain', 'binary', 'text'],
)
def test_what_diff_wrote_behind_a_leftover_stays(
    either_task: _Task, data: bytes, flags: tuple[str, ...]
) -> None:
    _, _, hunk = either_task.patch(_fix).partition('\n--- a/calc.py')
    leftover = either_task.patch(_write('__pycache__/calc.pyc', data), flags=flags)
    more = '--- /dev/null\n+++ b/more.txt\n@@ -0,0 +1 @@\n+more\n'

    result = either_task.run(f'{leftover}diff -u a/calc.py b/calc.py\n--- a/calc.py{hunk}{more}')

    assert (result.score, result.error_type) == (1.0, None), result.output
    assert result.output.endswith(f'\n{_LEFT_OUT}__pycache__/calc.pyc')


def test_a_binary_file_that_diff_names_behind_the_fix_spoils_nothing(either_task: _Task) -> None:
    patch = f'{either_task.patch(_fix)}Binary files a/left.db and b/left.db differ\n'

    result = either_task.run(patch)

    assert result.output == 'Patch applies cleanly; 1/1 test commands passed.'


def test_a_patch_that_diff_wrote_applies_as_before(repo_task: _Task) -> None:
    _, _, hunk = repo_task.patch(_fix).partition('\n--- a/calc.py')
    patch = f'Binary files a/left.db and b/left.db differ\n--- a/calc.py{hunk}'

    result = repo_task.run(f'```diff\n{patch}```')

    assert result.output == 'Patch applies cleanly; 1/1 test commands passed.'


def test_the_rest_of_the_patch_stays_as_it_is(repo_task: _Task) -> None:
    """Also CRLF line ends, and text that reads like what git writes of a binary file."""
    text = b'one\r\nBinary files a and b differ\r\nGIT binary patch\ndiff --git a/x.pyc b/x.pyc\n'

    result = repo_task.run(repo_task.patch(_fix, _write('notes.txt', text), _write('left.db')))

    assert result.score == 1.0, result.output
    assert result.output.endswith(f'\n{_LEFT_OUT}left.db')
    assert (repo_task.repo / 'notes.txt').read_bytes() == text


@pytest.mark.parametrize(
    'name', ['tests/helper.so', 'lib/__pycache__/calc.f-12.nbc', 'lib/old.pyc']
)
def test_the_guard_knows_compiled_files(tmp_path: Path, name: str) -> None:
    assert _runner()['_infra_reason'](tmp_path, name) == 'compiled code'
