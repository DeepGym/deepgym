"""A Dockerfile without a WORKDIR line. E2B's builder doesn't know the folder of its FROM image."""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.e2b_image_support import Registry, Template, stub_registry  # noqa: F401


@pytest.mark.parametrize(
    ('folder', 'dockerfile', 'lost'),
    [
        pytest.param(
            '/go', 'FROM python:stable\n# WORKDIR /a\nRUN <<A\nWORKDIR /b\nA\n', 1, id='lost'
        ),
        pytest.param('/go', 'FROM python:stable\nRUN make\nworkdir src\n', 0, id='a line for it'),
        pytest.param('', 'FROM python:stable\n', 0, id='the image has none'),
        pytest.param('/go', f'FROM quay.io/a/b@sha256:{"c" * 64}\n', 0, id='not known'),
    ],
)
def test_the_line_that_brings_it_back_is_named_once(
    tmp_path: Path,
    registry: Registry,
    monkeypatch: pytest.MonkeyPatch,
    folder: str,
    dockerfile: str,
    lost: int,
) -> None:
    """For each image, however many runs build the file at once. The template stays as it was."""
    from deepgym.sandboxes.e2b import images

    said: list[str] = []

    def slowly(message: str, *values: str) -> None:
        time.sleep(0.05)
        said.append(message % values)

    monkeypatch.setattr(images.logger, 'warning', slowly)
    monkeypatch.setattr('deepgym.error_text._warned', {})
    registry.workdir = folder

    for text in (dockerfile, dockerfile.replace('python', 'team/python')):
        (tmp_path / 'Dockerfile').write_text(text)
        with ThreadPoolExecutor(8) as runs:
            list(runs.map(images.build_context, [tmp_path] * 8))

    named = [re.search(r' image (\S+)\. .*: WORKDIR (\S+)$', line).group(1, 2) for line in said]
    assert named == [(image, '/go') for image in ('python:stable', 'team/python:stable')] * lost
    assert not any(template.workdir for template in Template.builds.values())
