"""What a build tells its agent when it starts the CLI: the launch prompt beside the guide."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

from deepgym.factory.builder_git import git_prompt
from deepgym.factory.builder_github import github_repository
from deepgym.factory.builder_request import REQUEST_FILE
from deepgym.factory.builder_sandbox import CURL, AgentName, source_origin

_REPAIRING = Path(__file__).with_name('repairing.md')
_REQUESTED = f'The request to build it from is in {REQUEST_FILE}. '
CODEX_NOTE = ' Delete with rm or rm -r: Codex runs no rm with -f.'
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
    prompt = (
        f'Read {guide}. Build one gym under envs/ from this source: {source!r}. '
        + (_REQUESTED if requested else '')
        + f'Run deepgym qa envs/<name> --mode {mode} for every QA check.'
        + git_prompt(history, remote)
    )
    if remote:
        origin = source_origin(source)
        prompt += (
            f' You can reach only {origin}/: to copy from it, use git clone -- URL '
            f'or {CURL} -- URL with a URL that starts there.'
        )
    if agent == 'claude':
        prompt += _claude_notes(source, headless)
    else:
        prompt += CODEX_NOTE
    if limits:
        prompt += f' {limits}'
    return prompt if headless else prompt + _LAST_WORDS


def repair_prompt(guide: str, agent: AgentName, gym: str, mode: str, headless: bool) -> str:
    """The prompt that starts the *agent* on the repair of the gym *gym* in its workspace, where the
    file *guide* says how a gym is made."""
    prompt = _REPAIRING.read_text(encoding='utf-8').format(guide=guide, gym=gym, mode=mode)
    prompt += _claude_notes('', headless) if agent == 'claude' else CODEX_NOTE
    return prompt if headless else prompt + _LAST_WORDS


def _claude_notes(source: str, headless: bool) -> str:
    """What a headless Claude Code is told no rule allows and, for an HTTP(S) source, how to save
    a download, and in both build modes where the request and fix of a source in a GitHub
    repository are. The rules match a command's text, so a quoted URL or a curl option of the
    agent's own is refused (seen with Claude Code 2.1.346)."""
    notes = ''
    if headless:
        notes = (
            ' No rule lets a command run mkdir, rm, mv or cp: make and change files with the '
            'file tools, and keep them in the workspace, not in $TMPDIR.'
        )
        if urlsplit(source).scheme in {'http', 'https'}:
            notes += ' Write a URL unquoted, and save a download in the workspace with > FILE.'
    if repository := github_repository(source):
        notes += (
            ' For the request and its fix, WebFetch can also read the pages under '
            f'{repository}/: its issues, pull requests and commits.'
        )
    return notes
