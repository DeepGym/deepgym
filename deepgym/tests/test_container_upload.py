"""Uploads into Docker and Apple containers, against a stand-in CLI that runs the upload's
shell command on this machine."""

import subprocess
from pathlib import Path

import pytest

from tests.docker_cli import exec_answering


def test_an_empty_upload_never_waits_for_stdin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An ``exec --interactive`` handed no input at all can leave the command waiting for an
    end of input that never comes, until the upload times out (seen with Docker on CI, for
    the empty reply file a final verifier gets and an empty Harbor script). After an action,
    that failed upload is the agent's judged 0."""
    real_run = subprocess.run

    def exec_(argv: list[str], stdin: bytes | None) -> subprocess.CompletedProcess:
        interactive = '--interactive' in argv
        if interactive and not stdin:
            raise subprocess.TimeoutExpired(argv, 120)
        shell = argv[argv.index('/bin/sh') :]
        return real_run(shell, input=stdin if interactive else b'', capture_output=True)

    box = exec_answering(monkeypatch, exec_)

    for name, content in (('empty', b''), ('reply', b'Schmidt')):
        path = tmp_path / name / 'final_reply.txt'
        box.upload(content, str(path))
        assert path.read_bytes() == content
