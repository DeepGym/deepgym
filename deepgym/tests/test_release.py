"""The release check refuses any build that isn't exactly the tagged version."""

import io
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

scripts_dir = Path(__file__).resolve().parent.parent / 'scripts'
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

from check_release import (  # noqa: E402
    CONSOLE_INDEX,
    SWAGGER_UI,
    SWAGGER_UI_FILES,
    changelog_problem,
    home_path_problem,
    release_problem,
)

ROOT = scripts_dir.parent


def _build(
    dist: Path,
    version: str,
    *,
    console: bool = True,
    left_out: tuple[str, ...] = (),
    in_wheel: dict[str, str] | None = None,
    in_sdist: dict[str, str] | None = None,
) -> None:
    """Write what ``python -m build`` would for *version*, a wheel and an sdist, each with the
    files named added to it."""
    with zipfile.ZipFile(dist / f'deepgym-{version}-py3-none-any.whl', 'w') as wheel:
        wheel.writestr('deepgym/__init__.py', '')
        if console:
            wheel.writestr(CONSOLE_INDEX, '<html></html>')
        for name in SWAGGER_UI_FILES:
            if name not in left_out:
                wheel.writestr(f'{SWAGGER_UI}/{name}', '')
        for name, text in (in_wheel or {}).items():
            wheel.writestr(name, text)
    with tarfile.open(dist / f'deepgym-{version}.tar.gz', 'w:gz') as sdist:
        for name, text in {'pyproject.toml': '', **(in_sdist or {})}.items():
            member = tarfile.TarInfo(f'deepgym-{version}/{name}')
            member.size = len(text.encode())
            sdist.addfile(member, io.BytesIO(text.encode()))


def test_a_clean_build_of_the_tagged_version_passes(tmp_path: Path) -> None:
    _build(tmp_path, '0.4.3')
    assert release_problem('0.4.3', tmp_path) is None


def test_a_tag_that_is_not_the_package_version_fails(tmp_path: Path) -> None:
    _build(tmp_path, '0.4.2')
    assert 'expected' in release_problem('0.4.3', tmp_path)


def test_stale_artifacts_in_dist_fail(tmp_path: Path) -> None:
    _build(tmp_path, '0.4.2')
    _build(tmp_path, '0.4.3')
    assert release_problem('0.4.3', tmp_path) is not None


def test_a_wheel_without_the_console_fails(tmp_path: Path) -> None:
    _build(tmp_path, '0.4.3', console=False)
    assert 'console UI' in release_problem('0.4.3', tmp_path)


def test_a_wheel_without_a_swagger_ui_file_or_its_license_fails(tmp_path: Path) -> None:
    _build(tmp_path, '0.4.3', left_out=('LICENSE', 'swagger-ui.css'))
    missing = [f'{SWAGGER_UI}/LICENSE', f'{SWAGGER_UI}/swagger-ui.css']

    problem = release_problem('0.4.3', tmp_path)

    # /docs loads these from the wheel, and the files may only be passed on with their license.
    assert problem.endswith(f'lacks the API reference files {missing}')


@pytest.mark.parametrize(
    'files',
    [
        {'in_wheel': {'deepgym/run.json': '{"output": "/Users/zoe.k/My work/run.jsonl"}'}},
        {'in_sdist': {'data/run.json': '{"output": "/home/zoe.k/run.jsonl"}'}},
        {'in_sdist': {'README.md': 'cd /Users/zoe.k'}},
        {'in_sdist': {'data/run.json': '/home/user/a /Users/Shared/b /Users/zoe.k'}},
        {'in_wheel': {'a.json': '/Users/zoe.k'}, 'in_sdist': {'data/b.json': '/Users/zoe.k'}},
        {'in_sdist': {'data/run.json': '/home/user2/run.jsonl'}},
        {'in_sdist': {'data/run.json': '/mnt/home/zoe.k/run.jsonl'}},
        {'in_sdist': {'data/run.json': 'file:///Users/zoe.k/run.jsonl'}},
        {'in_sdist': {'data/run.json': 'http://127.0.0.1:80/file?path=/Users/zoe.k/run.jsonl'}},
    ],
    ids=[
        'wheel',
        'sdist',
        'no slash after it',
        "beside some that are nobody's",
        'two files',
        "begins like one that is nobody's",
        'a home that is mounted',
        'a file address',
        'what a web address asks for',
    ],
)
def test_a_build_that_holds_somebodys_home_path_fails_and_names_the_files_alone(
    tmp_path: Path, files: dict[str, dict[str, str]]
) -> None:
    _build(tmp_path, '0.4.3', **files)

    problem = release_problem('0.4.3', tmp_path)

    assert 'home folder' in problem and 'zoe' not in problem  # the publish job's log is public
    for name in (name for added in files.values() for name in added):
        assert f'/{name}' in problem


@pytest.mark.parametrize('end', ['\\n', *'\\,;|()[]{}$*'])
def test_a_home_path_right_after_a_web_address_is_found(end: str) -> None:
    text = f'"https://example.org/a.html{end}/Users/zoe.k/run.jsonl"'

    assert home_path_problem([('data/run.json', text.encode())]) is not None


def test_examples_in_docs_and_tests_and_homes_that_are_nobodys_pass(tmp_path: Path) -> None:
    example = 'cd /Users/ann/work'
    nobodys = (
        "'/home/user/task.json', '/Users/Shared', '*/home/auth.json', f'/home/{user}', "
        "'/home/runner/work', '/home/daytona', https://example.com/home/start, "
        "'http://127.0.0.1:3400/Users/list'. It works in /home/user. All lie in /home/. "
        'It looks like /Users/...'
    )
    _build(
        tmp_path,
        '0.4.3',
        in_wheel={'deepgym/paths.py': nobodys},
        in_sdist={'docs/a/start.md': example, 'tests/test_a.py': example, 'src/paths.py': nobodys},
    )

    assert release_problem('0.4.3', tmp_path) is None


def test_no_file_that_ships_holds_somebodys_home_path() -> None:
    # What git tracks is what a clean build ships; a checkout can hold other files.
    tracked = subprocess.run(['git', 'ls-files', '-z'], cwd=ROOT, capture_output=True, text=True)
    if tracked.returncode:
        pytest.skip('not a git checkout')
    names = [
        name
        for name in tracked.stdout.split('\0')
        if (ROOT / name).is_file() and not name.startswith(('console-ui/', 'docs/', 'tests/'))
    ]

    assert len(names) > 500
    assert home_path_problem((name, (ROOT / name).read_bytes()) for name in names) is None


def _changelog(root: Path, *fragments: str) -> tuple[Path, Path]:
    """Write a CHANGELOG.md released up to 0.4.3, and the fragments named."""
    changelog = root / 'CHANGELOG.md'
    changelog.write_text('# Changelog\n\n## 0.4.3 (2026-12-04)\n\n- A fix.\n')
    folder = root / 'changelog.d'
    folder.mkdir()
    for name in fragments:
        (folder / name).write_text('### Fixed\n\n- Late fix.\n')
    return changelog, folder


def test_a_changelog_with_the_tagged_section_and_no_fragment_passes(tmp_path: Path) -> None:
    assert changelog_problem('0.4.3', *_changelog(tmp_path, '.gitkeep')) is None


def test_a_fragment_left_unfolded_fails(tmp_path: Path) -> None:
    problem = changelog_problem('0.4.3', *_changelog(tmp_path, 'late-fix.md'))

    assert problem.endswith("['late-fix.md']: run scripts/fold_changelog.py 0.4.3")


def test_a_file_that_is_not_a_fragment_fails(tmp_path: Path) -> None:
    # The fold would skip fix.MD, so its change would ship unreleased.
    problem = changelog_problem('0.4.3', *_changelog(tmp_path, '.gitkeep', 'fix.MD'))

    assert "holds ['fix.MD']" in problem


def test_a_changelog_without_the_tagged_section_fails(tmp_path: Path) -> None:
    # 0.4 is a prefix of the 0.4.3 section, not a section of its own.
    assert 'no "## 0.4 (date)" section' in changelog_problem('0.4', *_changelog(tmp_path))
