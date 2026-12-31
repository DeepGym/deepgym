"""The program that a Claude Code on this machine starts as DeepGym's MCP server. It passes each
line on to the DeepGym that listens at the socket given to it, and each answer back (see
:mod:`deepgym.claude_code_server`). It ends with either of them. Claude Code waits for it, so it
imports nothing but the standard library."""

import os
import socket
import sys
import threading
from typing import BinaryIO


def _pass(lines: BinaryIO, to: BinaryIO) -> None:
    try:
        for line in lines:
            to.write(line)
            to.flush()
    finally:  # One side is gone, so nobody waits for what the other half still could pass on.
        os._exit(0)


if __name__ == '__main__':
    deepgym = socket.socket(socket.AF_UNIX)
    deepgym.connect(sys.argv[1])
    answers = threading.Thread(target=_pass, args=(deepgym.makefile('rb'), sys.stdout.buffer))
    answers.start()
    _pass(sys.stdin.buffer, deepgym.makefile('wb'))
