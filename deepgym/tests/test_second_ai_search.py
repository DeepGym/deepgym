"""The search on the machine of a second AI for copies of what it must not see."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from deepgym.factory import second_ai_search
from deepgym.qa.solution_signs import blob_id
from tests.source_repo import commit, git

_HIDDEN = b'the grader\n'


def _search(root: Path, *sizes: int) -> dict[str, list]:
    """Run it as that machine does: by itself, with the standard library alone."""
    program = [sys.executable, '-I', '-S', second_ai_search.__file__, str(root), *map(str, sizes)]
    return json.loads(subprocess.run(program, check=True, capture_output=True).stdout)


def test_it_finds_each_file_of_that_length_and_follows_no_link(tmp_path: Path) -> None:
    copy = tmp_path / '.cache/deep/x'
    copy.parent.mkdir(parents=True)
    copy.write_bytes(_HIDDEN)
    (tmp_path / 'other').write_bytes(b'as long as\n')
    (tmp_path / 'longer').write_bytes(_HIDDEN * 2)
    (tmp_path / 'link').symlink_to(copy)
    (tmp_path / 'folder').symlink_to(copy.parent)

    digests = {path: digest for digest, path in _search(tmp_path, len(_HIDDEN))['files']}

    assert digests.keys() == {str(copy), str(tmp_path / 'other')}
    assert digests[str(copy)] == hashlib.sha256(_HIDDEN).hexdigest()


def test_it_finds_what_was_deleted_again_and_is_in_no_commit_any_more(tmp_path: Path) -> None:
    git(tmp_path, 'init', '-q')
    first = commit(tmp_path, {'a.py': b'pass\n'}, 'one')
    commit(tmp_path, {'test.sh': _HIDDEN}, 'two')
    git(tmp_path, 'reset', '-q', '--hard', first)

    found = _search(tmp_path, len(_HIDDEN))

    assert [blob_id(_HIDDEN), str(tmp_path / '.git')] in found['blobs'] and not found['files']


def test_it_names_a_repository_that_git_cannot_read(tmp_path: Path) -> None:
    (tmp_path / 'bare/objects').mkdir(parents=True)
    (tmp_path / 'bare/HEAD').write_text('no repository\n')

    assert _search(tmp_path, 1)['unread'] == [str(tmp_path / 'bare')]
