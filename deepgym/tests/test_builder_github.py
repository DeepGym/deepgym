"""A Claude Code build from a file in a GitHub repository can read the repository's pages."""

import json
from pathlib import Path

import pytest

from deepgym.factory.builder_github import github_repository
from deepgym.factory.builder_sandbox import AgentName, sandbox_args
from tests.test_builder_commands import _launch

_FILE = 'https://raw.githubusercontent.com/un33k/python-slugify/v8.0.4/slugify/slugify.py'


def _claude(source: str, tmp_path: Path) -> tuple[list[str], dict[str, object]]:
    """The allow rules and the shell's network settings of a headless Claude build."""
    claude = sandbox_args(
        'claude', source, 'docker', None, True, tmp_path / 'home', (), (), workspace=tmp_path
    )
    settings = json.loads(claude[claude.index('--settings') + 1])
    return settings['permissions']['allow'], settings['sandbox']['network']


def test_a_build_from_a_github_file_may_read_github_pages_but_its_shell_may_not(
    tmp_path: Path,
) -> None:
    """Two real builds from this file stopped at step 1 of the guide: the request and its
    fix are on the repository's github.com pages, which no rule let them read. Claude Code adds
    each WebFetch host to the shell's allowlist, so the shell is denied github.com by name."""
    rules, network = _claude(_FILE, tmp_path)
    assert [rule for rule in rules if rule.startswith('WebFetch(')] == [
        'WebFetch(domain:raw.githubusercontent.com)',
        'WebFetch(domain:github.com)',
    ]
    assert network == {
        'allowedDomains': ['raw.githubusercontent.com'],
        'strictAllowlist': True,
        'deniedDomains': ['github.com'],
    }


@pytest.mark.parametrize(
    ('source', 'host'),
    [
        ('https://github.com/un33k/python-slugify', 'github.com'),  # Its shell reaches it too.
        ('https://example.com/un33k/python-slugify/v8.0.4/slugify.py', 'example.com'),
        ('https://raw.githubusercontent.com/un33k', 'raw.githubusercontent.com'),  # No repository.
        ('https://gist.githubusercontent.com/un33k/0123/raw/x.py', 'gist.githubusercontent.com'),
    ],
)
def test_no_other_source_gets_another_host(source: str, host: str, tmp_path: Path) -> None:
    rules, network = _claude(source, tmp_path)
    assert [rule for rule in rules if rule.startswith('WebFetch(')] == [f'WebFetch(domain:{host})']
    assert network == {'allowedDomains': [host], 'strictAllowlist': True}


def test_codex_keeps_its_network_to_the_source_host(tmp_path: Path) -> None:
    codex = ' '.join(
        sandbox_args(
            'codex', _FILE, 'docker', None, True, tmp_path / 'home', (), (), workspace=tmp_path
        )
    )
    assert 'domains = {"raw.githubusercontent.com" = "allow"}' in codex
    assert 'github.com"' not in codex


@pytest.mark.usefixtures('bare_host', 'builds_dir')
@pytest.mark.parametrize(
    ('agent', 'source', 'named'),
    [
        ('claude', _FILE, True),
        ('claude', 'https://github.com/un33k/python-slugify', True),
        ('claude', 'https://example.com/un33k/python-slugify/v8.0.4/slugify.py', False),
        ('codex', _FILE, False),  # Codex has no WebFetch.
    ],
)
def test_the_prompt_names_the_repository_pages(
    agent: AgentName, source: str, named: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Told only that it could reach the source host, a real build never looked elsewhere."""
    prompt = _launch(agent, source, tmp_path, monkeypatch, headless=True)[-1]
    told = 'WebFetch can also read the pages under https://github.com/un33k/python-slugify/:'
    assert (told in prompt) == named


@pytest.mark.parametrize(
    ('source', 'repository'),
    [
        (_FILE, 'https://github.com/un33k/python-slugify'),
        (
            'https://raw.githubusercontent.com/a-b/c.d_e/refs/heads/main/x',
            'https://github.com/a-b/c.d_e',
        ),
        ('https://GitHub.com/un33k/python-slugify.git', 'https://github.com/un33k/python-slugify'),
        (
            'https://github.com/un33k/python-slugify/blob/v8.0.4/x.py',
            'https://github.com/un33k/python-slugify',
        ),
        ('https://github.com/un33k/.github', 'https://github.com/un33k/.github'),
        ('https://github.com/un33k', None),
        ('https://raw.githubusercontent.com/un33k/../x/y', None),
        ('https://raw.githubusercontent.com/un_33k/x/y', None),
        ('https://www.github.com/un33k/python-slugify', None),
        ('https://github.com.example.com/un33k/python-slugify', None),
        ('/home/me/un33k/python-slugify/slugify.py', None),
    ],
)
def test_github_repository(source: str, repository: str | None) -> None:
    assert github_repository(source) == repository
