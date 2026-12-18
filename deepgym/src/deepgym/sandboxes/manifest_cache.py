"""Registry manifests and image configs kept on disk by digest, for later processes.

Content at a digest never changes, so a kept file stays good for as long as it is intact:
every read checks its sha256, and a file that doesn't match is refused, so the caller
fetches it again and the good content takes its place.
"""

import hashlib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def folder() -> Path:
    """Where the files are kept: ``~/.deepgym/image-manifests``."""
    return Path.home() / '.deepgym' / 'image-manifests'


def digest(content: bytes) -> str:
    """The ``sha256:<hex>`` digest registries name *content* by."""
    return 'sha256:' + hashlib.sha256(content).hexdigest()


def _path(checked: str) -> Path:
    algorithm, _, hexdigest = checked.partition(':')
    return folder() / algorithm / hexdigest


def read(checked: str) -> bytes | None:
    """The content kept for *checked*, a digest the caller has checked is ``sha256:`` and
    64 hex digits, or None if none is kept or the file doesn't match it."""
    try:
        content = _path(checked).read_bytes()
    except OSError:
        return None
    return content if digest(content) == checked else None


def write(content: bytes) -> None:
    """Keep *content* under its own digest. A folder DeepGym can't write only costs later
    processes a registry request, so that is logged, not raised."""
    path = _path(digest(content))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    except OSError as exc:
        logger.warning('Could not keep an image manifest or config in %s: %s', path.parent, exc)
