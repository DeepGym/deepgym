"""scripts/build_e2b_cli_template.py: the E2B template CLI sessions boot has python3 and the
sqlite3 CLI beside both CLIs, and its build fails unless each tool is there."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

from deepgym.agents import cli_install_command
from tests.test_sandboxes import _install

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/build_e2b_cli_template.py'


class RecordedTemplate:
    """Stands in for e2b's Template builder: keeps each build step it is asked for."""

    def __init__(self) -> None:
        self.steps: list[tuple[str, object]] = []

    def from_node_image(self, version: str) -> RecordedTemplate:
        self.steps.append(('from_node_image', version))
        return self

    def apt_install(self, packages: list[str]) -> RecordedTemplate:
        self.steps.append(('apt_install', tuple(packages)))
        return self

    def run_cmd(self, command: str, user: str) -> RecordedTemplate:
        self.steps.append((f'run_cmd as {user}', command))
        return self


def test_the_cli_template_installs_its_tools_then_checks_each_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Without the e2b extra too, as in CI.
    _install(monkeypatch, 'e2b', {'Template': RecordedTemplate, 'TemplateClass': RecordedTemplate})

    base, packages, yarn, install, check = runpy.run_path(str(SCRIPT))['cli_template']().steps

    assert base == ('from_node_image', '22')
    assert {'python3', 'sqlite3', 'util-linux', 'sudo'} <= set(packages[1])
    assert yarn == (
        'run_cmd as root',
        'rm -f /usr/local/bin/yarn /usr/local/bin/yarnpkg && rm -rf /opt/yarn-v*',
    )
    assert install == ('run_cmd as root', cli_install_command())
    assert check == (
        'run_cmd as root',
        'claude --version && codex --version && python3 --version && sqlite3 --version && '
        'for tool in setpriv nsenter unshare useradd timeout node curl; '
        'do command -v "$tool" || exit 1; done',
    )


def test_the_e2b_sdk_takes_the_definition() -> None:
    template = pytest.importorskip('e2b').Template

    steps = template.to_dockerfile(runpy.run_path(str(SCRIPT))['cli_template']()).splitlines()

    assert any('sqlite3 --version' in step for step in steps)
