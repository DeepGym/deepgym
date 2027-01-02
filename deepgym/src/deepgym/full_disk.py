"""Whether a sandbox's own disk is too full to grade on, and whether that is why a verifier failed.

A final verifier that fails for lack of space, on a disk that filled while the agent worked, is the
agent's judged 0 (see :meth:`deepgym.session.Session.score`). Where sandboxes share a disk, another
one's agent may have filled it, so nothing is measured there.
"""

from __future__ import annotations

import re
from typing import Literal

from deepgym.image_python import _standalone
from deepgym.models import RunResult
from deepgym.solution_runtime import MIN_FREE_BYTES, MIN_FREE_INODES

JUDGED_0 = (
    'The disk was full when grading began, so the verifier could not grade the work. It had room '
    'when the agent began. Left then: {left}. If something other than the agent filled it, free '
    'some space and run this again. The verifier: {said}'
)
_NO_SPACE = re.compile(r'Verifier error: OSError: \[Errno (28|122)\] ')  # ENOSPC, EDQUOT


def measure(who: Literal['root', 'user'], folder: str) -> str:
    """Print what the file systems that a sandbox's verifier writes to, ``/tmp`` and the one of
    its *folder*, have left for *who*, for each one below the solution runtime's floor."""
    return _standalone('_room.py', who, str(MIN_FREE_BYTES), str(MIN_FREE_INODES), '/tmp', folder)


def crashed_for_space(result: RunResult) -> bool:
    """Whether the verifier ended with Python's own error for no disk space or quota, as the crash
    guard reports it (:func:`~deepgym.verifier_template.guard_crashes`). Any other error, one that
    it raised because of this one included, can have another reason."""
    return result.error_type == 'runtime_error' and bool(_NO_SPACE.match(result.output))
