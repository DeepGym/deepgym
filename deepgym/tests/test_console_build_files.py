"""GET /api/builds/{id}/files/{path}: one workspace file, and nothing outside the workspace."""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from deepgym.console.build_files import list_files, read_file
from tests.build_records import a_build, a_report, a_workspace
from tests.console_client import make_client


def test_a_workspace_file_is_served_whole(tmp_path: Path) -> None:
    build = a_build(a_report('pass'), workspace=str(a_workspace(tmp_path)))
    files = f'/api/builds/{build.id}/files'
    client = make_client(tmp_path)

    text = client.get(f'{files}/envs/ledger/task.md').json()
    binary = client.get(f'{files}/envs/ledger/data.bin').json()

    assert text == {'path': 'envs/ledger/task.md', 'bytes': 21, 'text': 'Sum the ledger in €'}
    assert binary == {'path': 'envs/ledger/data.bin', 'bytes': 3, 'text': None}


@pytest.mark.skipif(os.geteuid() == 0, reason='root reads any file')
def test_a_listed_file_the_server_may_not_read_is_named_unreadable_not_missing(
    tmp_path: Path,
) -> None:
    workspace = a_workspace(tmp_path)
    (workspace / 'envs' / 'ledger' / 'task.md').chmod(0)
    build = a_build(a_report('fail'), workspace=str(workspace))
    client = make_client(tmp_path)

    listed = [file['path'] for file in client.get(f'/api/builds/{build.id}').json()['files']]
    response = client.get(f'/api/builds/{build.id}/files/envs/ledger/task.md')

    assert 'envs/ledger/task.md' in listed
    assert (response.status_code, response.json()) == (
        422,
        {
            'detail': 'envs/ledger/task.md is in the workspace, but it cannot be read: '
            'Permission denied'
        },
    )


@pytest.mark.parametrize(
    'path',
    [
        '%2e%2e/outside/secret.txt',
        'envs/%2e%2e/%2e%2e/outside/secret.txt',
        'envs/ledger/link.txt',
        'envs/ledger/hard-link.txt',
        'linked/secret.txt',
        '/etc/hosts',
        'envs/%2e/ledger/task.md',  # A client resolves a plain "." or ".." before it sends.
        'envs//ledger/task.md',
        'envs/ledger',
        'pipe',
        'missing.txt',
        '',
    ],
)
def test_no_path_leaves_the_workspace(tmp_path: Path, path: str) -> None:
    build = a_build(a_report('pass'), workspace=str(a_workspace(tmp_path)))

    response = make_client(tmp_path).get(f'/api/builds/{build.id}/files/{path}')

    assert response.status_code == 404
    assert f'Build {build.id} has no file' in response.json()['detail']


@pytest.mark.parametrize('given', [True, False])
def test_a_request_is_the_builders_file_only_in_a_build_that_was_given_one(
    given: bool, tmp_path: Path
) -> None:
    workspace = a_workspace(tmp_path)
    (workspace / 'REQUEST.md').write_text('The words of an issue')
    kept = str(tmp_path / 'kept' / 'REQUEST.md') if given else None
    build = a_build(a_report('pass'), workspace=str(workspace), request=kept)
    assert ('REQUEST.md' in [file.path for file in list_files(build)]) is not given


def test_a_workspace_that_is_a_link_shows_no_files(tmp_path: Path) -> None:
    real = a_workspace(tmp_path)
    link = tmp_path / 'link'
    link.symlink_to(real, target_is_directory=True)
    build = a_build(a_report('pass'), workspace=str(link))

    detail = make_client(tmp_path).get(f'/api/builds/{build.id}').json()

    assert detail['files'] == [] and read_file(build, 'SOURCE.md') is None
    assert read_file(build.model_copy(update={'workspace': str(real)}), 'SOURCE.md') is not None
    assert read_file(build, '../outside/secret.txt') is None


@pytest.mark.skipif(os.geteuid() == 0, reason='root can open any folder')
def test_a_folder_the_server_may_not_open_is_left_out_and_the_log_says_so(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    workspace = a_workspace(tmp_path)
    build = a_build(a_report('pass'), workspace=str(workspace))
    (workspace / 'envs').chmod(0)
    try:
        listed = list_files(build)
    finally:
        (workspace / 'envs').chmod(0o700)  # pytest removes the folder afterwards.

    assert [file.path for file in listed] == ['SOURCE.md', 'qa/ledger.json']
    assert f'The files of build {build.id} are not listed in full: PermissionError' in caplog.text


@pytest.mark.skipif(os.geteuid() == 0, reason='root can open any folder')
def test_a_link_to_a_folder_is_not_opened(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    build = a_build(a_report('pass'), workspace=str(a_workspace(tmp_path)))
    whole = list_files(build)
    (tmp_path / 'outside').chmod(0)  # The workspace's ``linked`` points at it.
    try:
        listed = list_files(build)
    finally:
        (tmp_path / 'outside').chmod(0o700)  # pytest removes the folder afterwards.

    assert listed == whole
    assert caplog.text == ''  # Opening it would have failed, and the log would say so.


@pytest.mark.skipif(os.geteuid() == 0, reason='root can search any folder')
@pytest.mark.parametrize('inside', ['notes.md', 'deeper/notes.md'])
def test_a_folder_the_server_may_list_but_not_search_is_left_out_and_the_log_says_so(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, inside: str
) -> None:
    workspace = a_workspace(tmp_path)
    build = a_build(a_report('pass'), workspace=str(workspace))
    whole = list_files(build)
    kept_out = workspace / 'locked' / inside
    kept_out.parent.mkdir(parents=True)
    kept_out.write_text('x')
    (workspace / 'locked' / 'more.md').write_text('x')
    (workspace / 'locked').chmod(0o600)  # Its names can be read, what they name cannot.
    try:
        listed = list_files(build)
    finally:
        (workspace / 'locked').chmod(0o700)  # pytest removes the folder afterwards.

    assert listed == whole
    # Two names are kept out for one reason, and the log says it once.
    assert caplog.text.count(f'The files of build {build.id} are not listed in full') == 1
    assert 'PermissionError' in caplog.text


def test_a_walk_that_cannot_go_on_keeps_what_it_listed_and_the_log_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    build = a_build(a_report('pass'), workspace=str(a_workspace(tmp_path)))
    walk = os.fwalk

    def too_deep_after_one_folder(*args: object, **options: object) -> Iterator[object]:
        folders = walk(*args, **options)
        yield next(folders)
        # What os.fwalk raises about 1,000 folders down on Python 3.10 and 3.11.
        raise RecursionError('maximum recursion depth exceeded')

    monkeypatch.setattr(os, 'fwalk', too_deep_after_one_folder)

    listed = list_files(build)

    assert [file.path for file in listed] == ['SOURCE.md']
    assert f'The files of build {build.id} are not listed in full: RecursionError' in caplog.text
