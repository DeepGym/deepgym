"""Start a recorded build again from the DeepGym UI, as a ``deepgym build`` of its own."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from uuid import uuid4

from deepgym.factory.build_record import BuildRecord
from deepgym.factory.build_store import BUILD_ID_ENV, BUILDS_DIR_ENV, build_file, load_build
from deepgym.qa.report import QA_DIR_ENV

_POLL_SECONDS = 0.05


def start_again(record: BuildRecord, directory: Path, qa_dir: Path) -> BuildRecord:
    """Start *record*'s build again, headless, and return the new build's record.

    The new build is a ``deepgym build`` process in a session of its own, so it goes on if
    this server stops. It makes its workspace beside the first one, named by the first 8
    characters of its id. It writes its record in *directory* and its gate's QA report in
    *qa_dir*, where this server reads them. What it prints, and what the agent CLI prints
    on stderr, goes to ``<id>.log`` in *directory* as it is.

    Raises:
        ValueError: If the build did not start. The message is what the command printed
            after ``Error:``, or why it could not be started at all.
    """
    build_id = uuid4().hex
    workspace = Path(record.workspace).with_name(f'deepgym-build-{build_id[:8]}')
    arguments = [*record.arguments(headless=True), '--out', str(workspace)]
    env = {
        **os.environ,
        BUILD_ID_ENV: build_id,
        BUILDS_DIR_ENV: str(directory),
        # The command starts in *directory*, where a relative folder would be another one.
        QA_DIR_ENV: str(qa_dir.resolve()),
    }
    output = build_file(directory, build_id, '.log')
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with open(os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as log:
            process = subprocess.Popen(
                [sys.executable, '-m', 'deepgym', *arguments],
                # ``python -m`` takes a module from the folder it starts in before any
                # other. *directory* holds build records and nothing Python can import.
                cwd=directory,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    except OSError as exc:
        raise ValueError(f'Cannot start a build from {directory}: {exc}') from exc
    # The command checks its arguments and makes its workspace, then writes its record:
    # until the record is there or the command has exited, there is nothing to answer with.
    while (started := load_build(directory, build_id)) is None and process.poll() is None:
        time.sleep(_POLL_SECONDS)
    started = started or load_build(directory, build_id)
    if started is None:
        raise ValueError(_refusal(output, process.returncode))
    threading.Thread(target=process.wait, daemon=True).start()  # Reap it when it ends.
    return started


def _refusal(output: Path, code: int) -> str:
    """Return why the command exited before it had a record: its last ``Error:`` line on."""
    text = output.read_text(encoding='utf-8', errors='replace')
    _, found, message = f'\n{text}'.rpartition('\nError: ')
    if found:
        return message.strip()
    return f'deepgym build exited with code {code} before it started. Its output is in {output}.'
