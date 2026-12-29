"""What an image declares as a volume, such as the folder of a database, goes with its container."""

import subprocess
from pathlib import Path

import pytest

from deepgym.sandboxes.docker import DockerContainer
from tests.live_providers import needs_live

pytestmark = [pytest.mark.xdist_group('live-containers'), *needs_live('docker')]


def _docker(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(['docker', *args], capture_output=True, text=True, check=False)


def test_no_volume_outlives_its_container(tmp_path: Path) -> None:
    (tmp_path / 'Dockerfile').write_text('FROM python:3.12-slim\nVOLUME /data\n')
    box = DockerContainer(image=DockerContainer.build(tmp_path))
    volume = _docker('inspect', '--format', '{{(index .Mounts 0).Name}}', box.id).stdout.strip()

    assert box.delete()

    assert volume and _docker('volume', 'inspect', volume).returncode == 1
