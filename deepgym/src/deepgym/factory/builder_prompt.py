"""What a build tells its agent when it starts the CLI: the launch prompt beside the guide."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

from deepgym.factory.builder_codex import lets_git_clone, reads_only
from deepgym.factory.builder_git import git_prompt
from deepgym.factory.builder_github import github_repository
from deepgym.factory.builder_request import REQUEST_FILE
from deepgym.factory.builder_rules import rule_alone
from deepgym.factory.builder_sandbox import CURL, AgentName, source_origin

_REPAIRING = Path(__file__).with_name('repairing.md')
_REQUESTED = f'The request to build it from is in {REQUEST_FILE}. '
# Python checks more strictly from 3.13 on, and that certificate lacks the Authority Key Identifier
# (Codex 0.180.0).
CODEX_FETCH = (
    "Fetch pages with curl: Python 3.13 and later refuses the certificate of Codex's proxy."
)
CODEX_NOTE = ' Delete with rm or rm -r: Codex runs no rm with -f.'
_BY_COMMANDS = (
    " Read the source with commands, such as cat and grep. Your Read, Grep and Glob tools don't "
    'open it, because another path differs from its path only in letter case.'
)
_LAST_WORDS = (
    ' Once the gym passes, or if you cannot finish, end your last message by asking the person to '
    'type /exit: the build checks the gym only after this session.'
)


def launch_prompt(
    guide: str,
    agent: AgentName,
    source: str,
    mode: str,
    history: Path | None,
    headless: bool,
    limits: str,
    *,
    requested: bool,
) -> str:
    """The prompt that starts the *agent* on *source*, with the file *guide* to read first.

    *limits* is what the gate cannot decide with *mode* (see
    :func:`~deepgym.factory.builder_start.check_ready`). With *requested*, the workspace holds the
    words of a request.
    """
    remote = urlsplit(source).scheme in {'http', 'https'}
    clones = remote and (agent != 'codex' or lets_git_clone(source))
    prompt = (
        f'Read {guide}. Build one gym under envs/ from this source: {source!r}. '
        + (_REQUESTED if requested else '')
        + f'Run deepgym qa envs/<name> --mode {mode} for every QA check.'
        + git_prompt(history, clones)
    )
    if remote:
        clone = 'git clone -- URL or ' if clones else ''
        prompt += (
            f' You can reach only {source_origin(source)}/: to copy from it, use {clone}'
            f'{CURL} -- URL with a URL that starts there.'
        )
        if agent == 'claude':
            prompt += _claude_notes(source, headless)
        else:
            prompt += _codex_notes(source)
    elif agent == 'claude' and not rule_alone('Read', Path(source)):
        prompt += _BY_COMMANDS
    if agent == 'codex':
        prompt += CODEX_NOTE
    if limits:
        prompt += f' {limits}'
    return prompt if headless else prompt + _LAST_WORDS


def resume_prompt(history: Path | None, commit: str | None) -> str:
    """What an agent whose build was stopped is told when it goes on. The *history* of its source
    lies in a new place then. If the source is no longer at the *commit* that it was at, that is
    given."""
    stay = (
        f' The source has changed since: it was at commit {commit} when this build began, and HEAD '
        'is another one now. Stay with the first: a file in the source folder may be newer.'
    )
    return (
        'This build was stopped, and it goes on now in the same workspace. Files may have changed '
        'there meanwhile. Go on where you stopped. If something was missing then, look again '
        f'whether it is there.{stay if commit else ""}{git_prompt(history, remote=False)}'
    )


def repair_prompt(guide: str, agent: AgentName, gym: str, mode: str, headless: bool) -> str:
    """The prompt that starts the *agent* on the repair of the gym *gym* in its workspace, where the
    file *guide* says how a gym is made."""
    prompt = _REPAIRING.read_text(encoding='utf-8').format(guide=guide, gym=gym, mode=mode)
    if agent == 'codex':
        prompt += CODEX_NOTE
    return prompt if headless else prompt + _LAST_WORDS


def _codex_notes(source: str) -> str:
    """What Codex is told about an HTTP(S) *source*: what its commands get there and what they do
    not, and that the person has to hear of the rest."""
    number = " In GitLab's API, name a project by its number." if lets_git_clone(source) else ''
    return (
        f' {reads_only(source)}{number} {CODEX_FETCH} If the gym needs more than that, say in your '
        'last message what it is.'
    )


def _claude_notes(source: str, headless: bool) -> str:
    """What Claude Code is told about an HTTP(S) *source*: headless, what no rule allows and how to
    save a download, and in both build modes where the request and fix of a source in a GitHub
    repository are. The rules match a command's text, so a quoted URL or a curl option of the
    agent's own is refused (seen with Claude Code 2.1.346)."""
    notes = ''
    if headless:
        notes = (
            ' No rule lets a command run a script of yours, mkdir, rm, mv or cp: make and change '
            'files with the file tools, and keep them in the workspace, not in $TMPDIR. Write a '
            'URL unquoted, and save a download in the workspace with > FILE.'
        )
    if repository := github_repository(source):
        notes += (
            ' For the request and its fix, WebFetch can also read the pages under '
            f'{repository}/: its issues, pull requests and commits.'
        )
    return notes
