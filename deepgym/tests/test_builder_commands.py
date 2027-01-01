"""The commands a build tells its agent to run are ones the agent can run, and no more."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.factory.builder import build
from deepgym.factory.builder_codex import reads_only
from deepgym.factory.builder_git import git_prefix
from deepgym.factory.builder_prompt import CODEX_FETCH, CODEX_NOTE, repair_prompt
from deepgym.factory.builder_sandbox import CURL, AgentName, sandbox_args

pytestmark = pytest.mark.usefixtures('bare_host')

_ORIGIN = 'https://raw.githubusercontent.com'
_PATH = '/un33k/python-slugify/v8.0.4/slugify/slugify.py'


def _launch(
    agent: AgentName,
    source: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headless: bool,
    mode: str = 'docker',
) -> list[str]:
    """Build from *source* with a stand-in *agent* CLI, and return the arguments it got."""
    fake = tmp_path / 'bin' / agent
    fake.parent.mkdir()
    fake.write_text(
        f'#!{sys.executable}\nimport json, sys\nfrom pathlib import Path\n'
        "Path('argv.json').write_text(json.dumps(sys.argv[1:]))\nsys.exit(17)\n"
    )
    fake.chmod(0o755)
    monkeypatch.setenv('PATH', os.pathsep.join([str(fake.parent), os.environ['PATH']]))
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'not-a-real-key')
    monkeypatch.setenv('OPENAI_API_KEY', 'not-a-real-key')
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'qa'))
    workspace = tmp_path / 'output'
    with pytest.raises(ValueError, match='exited with code 17'):
        build(
            source,
            agent,
            workspace,
            headless=headless,
            mode=mode,
            unsafe_local_qa=mode == 'local',
        )
    return json.loads((workspace / 'argv.json').read_text())


@pytest.mark.parametrize('origin', [_ORIGIN, 'https://GitHub.com:8443'])
def test_the_fetch_the_prompt_names_is_one_claude_code_allows(
    origin: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> None:
    """Claude Code refuses a command with a word starting with = (zsh equals expansion), and
    its rules match the origin as written, port and case included."""
    argv = _launch('claude', origin + _PATH, tmp_path, monkeypatch, headless=True)
    rules = json.loads(argv[argv.index('--settings') + 1])['permissions']['allow']
    named = re.search(r'or (curl .+?) -- URL', argv[-1])
    assert named and f'Bash({named[1]} -- {origin}/*)' in rules
    assert not [word for word in named[1].split() if word.startswith('=')]
    # Told only "the source host", the agent tried to clone github.com four times.
    assert f'You can reach only {origin}/:' in argv[-1]
    assert f'Bash(git clone -- {origin}/*)' in rules


_NOTE = (
    ' No rule lets a command run a script of yours, mkdir, rm, mv or cp: make and change files'
    ' with the file tools, and keep them in the workspace, not in $TMPDIR. Write a URL unquoted,'
    ' and save a download in the workspace with > FILE.'
)
_PAGES = (
    ' For the request and its fix, WebFetch can also read the pages under'
    ' https://github.com/un33k/python-slugify/: its issues, pull requests and commits.'
)
_LAST_WORDS = (
    ' Once the gym passes, or if you cannot finish, end your last message by asking the person to'
    ' type /exit: the build goes on only after this session.'
)
_READS = (
    f" {reads_only(_ORIGIN + _PATH)} In GitLab's API, name a project by its number. {CODEX_FETCH}"
    ' If the gym needs more than that, say in your last message what it is.'
)
_COPY = (
    f' You can reach only {_ORIGIN}/: to copy from it, use git clone -- URL or {CURL} -- URL'
    ' with a URL that starts there.'
)


@pytest.mark.parametrize(
    ('agent', 'remote', 'headless', 'ending'),
    [
        ('claude', True, True, _COPY + _NOTE + _PAGES),
        # In a terminal, and with a folder for a source, every command may run.
        ('claude', True, False, _COPY + _PAGES + _LAST_WORDS),
        ('claude', False, True, ' --mode docker for every QA check.'),
        # Its sandbox lets its commands write in the workspace.
        ('codex', True, True, _COPY + _READS + CODEX_NOTE),
    ],
)
def test_a_claude_build_is_told_what_no_rule_allows(
    agent: AgentName,
    remote: bool,
    headless: bool,
    ending: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builds_dir: Path,
) -> None:
    """A real headless build had 8 of its 17 Bash commands refused before they ran: mkdir,
    $TMPDIR, an ls outside the workspace, and curl with a quoted URL or its own -o. A Codex
    build is told the same origin and fetch, and how to delete a file."""
    local = tmp_path / 'source.py'
    local.write_text('VALUE = 1\n')
    source = _ORIGIN + _PATH if remote else str(local)
    prompt = _launch(agent, source, tmp_path, monkeypatch, headless)[-1]
    assert prompt.endswith(ending)
    assert ('No rule lets' in prompt) == (agent == 'claude' and headless and remote)


@pytest.mark.parametrize(
    ('agent', 'source', 'clones'),
    [
        ('codex', 'https://127.0.0.1:9/team/project', True),
        ('codex', 'http://127.0.0.1:9/team/project', False),
        ('codex', 'https://127.0.0.1:9/@team%2Fproject', False),
        ('claude', 'http://127.0.0.1:9/team/project', True),
    ],
)
def test_the_prompt_offers_a_clone_only_where_the_network_lets_one_through(
    agent: AgentName,
    source: str,
    clones: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    builds_dir: Path,
) -> None:
    prompt = _launch(agent, source, tmp_path, monkeypatch, headless=True)[-1]
    offers = ('For Git history, clone the source repository', 'use git clone -- URL or curl')
    assert [offer in prompt for offer in offers] == [clones, clones]
    assert (f'{CODEX_FETCH} If the gym' in prompt) == (agent == 'codex')
    assert (reads_only(source) in prompt) == (agent == 'codex')
    assert ('name a project by its number' in prompt) == (clones and agent == 'codex')
    assert f'{CURL} -- URL with a URL that starts there.' in prompt


def test_a_repair_with_claude_code_may_run_every_command_and_is_told_of_no_limit() -> None:
    claude = repair_prompt('GUIDE', 'claude', 'gym', 'docker', headless=True)
    assert 'No rule lets' not in claude
    assert repair_prompt('GUIDE', 'codex', 'gym', 'docker', headless=True) == claude + CODEX_NOTE


@pytest.mark.skipif(shutil.which('curl') is None, reason='needs curl')
def test_the_fetch_tries_http_and_refuses_every_other_protocol(tmp_path: Path) -> None:
    (tmp_path / 'local.txt').write_text('a file the source host never served')

    def fetch(url: str) -> subprocess.CompletedProcess[str]:
        command = [*CURL.split(), '--noproxy', '*', '--', url]
        return subprocess.run(command, capture_output=True, text=True, check=False)

    for url in ((tmp_path / 'local.txt').as_uri(), 'ftp://127.0.0.1:9/', 'dict://127.0.0.1:9/'):
        refused = fetch(url)
        assert (refused.returncode, refused.stdout) == (1, '') and 'disabled' in refused.stderr
    for url in ('http://127.0.0.1:9/', 'https://127.0.0.1:9/'):
        assert 'disabled' not in fetch(url).stderr  # Nothing listens there.


def test_a_build_from_a_web_source_gets_these_rules_and_no_more(tmp_path: Path) -> None:
    def rules(headless: bool) -> list[str]:
        source, home = _ORIGIN + _PATH, tmp_path / 'home'
        claude = sandbox_args(
            'claude', source, 'docker', headless, home, (), (), workspace=tmp_path
        )
        return json.loads(claude[claude.index('--settings') + 1])['permissions']['allow']

    edits = ['Edit(./**)', f'Edit(/{tmp_path}/**)']  # After a cd into the clone, ./ is the clone.
    pages = ['WebFetch(domain:raw.githubusercontent.com)', 'WebFetch(domain:github.com)']
    alone = rules(headless=True)
    git = [rule for rule in alone if rule.startswith(f'Bash({git_prefix(None)} ')]
    assert len(git) == 4  # log, show, ls-tree and rev-parse, in the agent's own clone.
    assert [rule for rule in alone if rule not in git] == [
        *edits,
        'Bash(deepgym --help)',
        'Bash(deepgym qa --help)',
        'Bash(deepgym run --help)',
        'Bash(deepgym new *)',
        'Bash(deepgym qa envs/* --mode docker)',
        'Bash(deepgym qa envs/* --mode docker --mutants)',
        'Bash(deepgym run envs/* --solution *)',
        'Bash(cd *)',
        f'Bash(git clone -- {_ORIGIN}/*)',
        f'Bash({CURL} -- {_ORIGIN}/*)',
        *pages,
    ]
    # In a terminal a person sees what a command does, and any command runs.
    watched = [rule for rule in rules(headless=False) if not rule.startswith('Read(')]
    assert watched == [*edits, 'Bash', *pages]
