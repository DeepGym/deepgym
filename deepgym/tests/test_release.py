"""The release check refuses any build that isn't exactly the tagged version."""

import sys
import zipfile
from pathlib import Path

scripts_dir = Path(__file__).resolve().parent.parent / 'scripts'
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

from check_release import (  # noqa: E402
    CONSOLE_INDEX,
    SWAGGER_UI,
    SWAGGER_UI_FILES,
    changelog_problem,
    release_problem,
)


def _build(
    dist: Path, version: str, *, console: bool = True, left_out: tuple[str, ...] = ()
) -> None:
    """Write what ``python -m build`` would for *version*: a wheel and an sdist."""
    with zipfile.ZipFile(dist / f'deepgym-{version}-py3-none-any.whl', 'w') as wheel:
        wheel.writestr('deepgym/__init__.py', '')
        if console:
            wheel.writestr(CONSOLE_INDEX, '<html></html>')
        for name in SWAGGER_UI_FILES:
            if name not in left_out:
                wheel.writestr(f'{SWAGGER_UI}/{name}', '')
    (dist / f'deepgym-{version}.tar.gz').write_bytes(b'')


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
