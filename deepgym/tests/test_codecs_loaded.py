"""Python opens a codec's file at its first use. If that fails while threads ask for the codec
together, it is unknown from then on. So the library loads those it needs when it is imported."""

import subprocess
import sys

import pytest

FIRST_USE_WITHOUT_A_FREE_FILE = """
import resource
import deepgym
from deepgym.redaction import redact_text

resource.setrlimit(resource.RLIMIT_NOFILE, (3, 3))
print({use})
"""


@pytest.mark.parametrize(
    ('use', 'result'),
    [
        (r"redact_text(r'\ud83d\ude00: my-key-123', ['my-key-123'])", r'\ud83d\ude00: [REDACTED]'),
        ("'api.example.com'.encode('idna')", "b'api.example.com'"),
    ],
    ids=['hide a value', 'look up a host'],
)
def test_a_process_that_can_open_no_file_still_has_the_codecs_to(use: str, result: str) -> None:
    command = [sys.executable, '-c', FIRST_USE_WITHOUT_A_FREE_FILE.replace('{use}', use)]
    run = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert run.stdout == f'{result}\n', run.stderr
