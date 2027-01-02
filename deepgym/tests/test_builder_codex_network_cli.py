"""What a Codex build's commands get from the host of its source, what never gets there, and how a
build ends that needed more: the real Codex with a build's arguments, a git server on 127.0.0.1 and
a stand-in model. No request leaves the machine. Skipped without Codex. Run with Codex 0.157.0 and
0.180.0 and Python 3.12 to 3.15 on macOS and Ubuntu 24.04.
"""

import os
import ssl
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from deepgym.cli import main
from deepgym.factory import builder_steps
from deepgym.factory.builder_codex import in_sandbox, reads_only
from deepgym.factory.stand_in_model import Answering
from tests.cli_relay_stand_ins import certificates
from tests.codex_stand_in import run_codex
from tests.test_builder_codex_cli import _run
from tests.test_builder_reads_cli import _cli, _record, pytestmark, real_run

__all__ = ['pytestmark']  # Bound here so pytest finds it.
_STATUS = ('curl', '-sS', '-o', '/dev/null', '-w', '%{http_code}')
_PYTHON = 'import sys, urllib.request as r; print(r.urlopen(sys.argv[1]).status)'


class _Site(Answering):
    """A host with one git repository, *repository*, at /team/project.git, and a page at every
    other path. Each request that reaches it goes to *seen*, as its method and path."""

    repository: Path
    seen: list[str]

    def _git(self, *options: str, asked: bytes = b'') -> bytes:
        command = ['git', 'upload-pack', '--stateless-rpc', *options, str(self.repository)]
        return subprocess.run(command, input=asked, capture_output=True, check=True).stdout

    def do_GET(self) -> None:  # noqa: N802
        self.seen.append(f'GET {self.path}')
        if self.path != '/team/project.git/info/refs?service=git-upload-pack':
            return self.send('text/plain', b'a page')
        head, refs = b'001e# service=git-upload-pack\n0000', self._git('--advertise-refs')
        self.send('application/x-git-upload-pack-advertisement', head + refs)

    def do_POST(self) -> None:  # noqa: N802
        self.seen.append(f'POST {self.path}')
        asked = self.rfile.read(int(self.headers['content-length']))
        self.send('application/x-git-upload-pack-result', self._git(asked=asked))


@contextmanager
def _served(folder: Path, scheme: str) -> Iterator[tuple[str, list[str], dict[str, str]]]:
    """Serve a :class:`_Site`: yield its address, the requests that reach it, and the variable that
    makes Codex trust its certificate, as it trusts those the system does."""
    work, bare = folder / 'work', folder / 'project.git'
    mine = {**os.environ, 'GIT_CONFIG_GLOBAL': os.devnull, 'GIT_CONFIG_NOSYSTEM': '1'}
    named = ['-c', 'user.name=Site', '-c', 'user.email=site@example.com']
    quiet = ['-c', 'maintenance.auto=false']  # else its lock can be in the way of the clone
    for command in (
        ['init', '-q', str(work)],
        ['-C', str(work), *named, *quiet, 'commit', '-q', '--allow-empty', '-m', 'the first one'],
        ['clone', '-q', '--bare', str(work), str(bare)],
    ):
        subprocess.run(['git', *command], env=mine, check=True)
    seen: list[str] = []
    site = type('Site', (_Site,), {'repository': bare, 'seen': seen})
    trust = {}
    with ThreadingHTTPServer(('127.0.0.1', 0), site) as server:
        if scheme == 'https':
            authority, *pair = certificates(folder)
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(*pair)
            server.socket = context.wrap_socket(server.socket, server_side=True)
            trust = {'SSL_CERT_FILE': str(authority)}
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f'{scheme}://127.0.0.1:{server.server_address[1]}', seen, trust
        server.shutdown()


@pytest.mark.parametrize('scheme', ['https', 'http'])
def test_codex_commands_read_from_the_host_of_the_source_and_change_nothing_there(
    scheme: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over HTTPS they can clone too. The prompt offers a clone only then. If Python 3.13 or later
    gets a page there, Codex's certificate has changed: take CODEX_FETCH out of the prompt."""
    _cli('codex')
    with _served(tmp_path, scheme) as (origin, seen, trust):
        source = f'{origin}/team/project.git'
        workspace, argv, env = _record('codex', source, tmp_path, monkeypatch)

        def run(*command: str) -> subprocess.CompletedProcess[str]:
            sandboxed = [argv[0], *in_sandbox(argv, workspace, *command)]
            return subprocess.run(
                sandboxed, cwd=workspace, env=env | trust, capture_output=True, text=True
            )

        page = run(*_STATUS, '--', f'{origin}/a/page')
        python = run('python3', '-c', _PYTHON, f'{origin}/a/page')
        cloned = run('git', 'clone', '-q', '--', source, 'clone')
        reading = list(seen)
        refused = [
            run(*_STATUS, *method, '--', f'{origin}/a/page').stdout
            for method in (('-d', 'text'), ('-X', 'PUT', '-d', 'text'), ('-X', 'DELETE'))
        ]

    assert page.stdout == '200', page.stderr
    trusted = scheme == 'http' or sys.version_info < (3, 13)
    assert python.stdout == ('200\n' if trusted else ''), python.stderr
    assert ('Missing Authority Key Identifier' in python.stderr) == (not trusted)
    assert (cloned.returncode == 0) == (scheme == 'https'), cloned.stderr
    assert (workspace / 'clone').is_dir() == (scheme == 'https')
    assert refused == ['403'] * 3 and seen == reading
    assert ('git clone -- URL' in argv[-1]) == (scheme == 'https')


@pytest.mark.parametrize(
    ('scheme', 'command', 'refusal'),
    [
        ('http', 'git clone -- {}/team/project.git', 'request method is blocked'),
        ('https', 'curl -fsSL -- {}/api/v4/projects/team%2Fproject', 'error: 403'),
        ('https', "curl -fsSL -d '{{}}' -- {}/api", 'error: 403'),
    ],
    ids=['a clone over http', 'an encoded slash', 'a POST'],
)
def test_a_build_that_needed_more_than_reading_says_so_at_its_end(
    scheme: str,
    command: str,
    refusal: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _cli('codex')
    real_run('codex', tmp_path, monkeypatch)
    with _served(tmp_path, scheme) as (origin, seen, trust):
        said: list[str] = []

        def run_cli(
            argv: list[str], cwd: Path, env: dict[str, str], **_: object
        ) -> subprocess.CompletedProcess[str]:
            """The build's own Codex session, with a model that asks for *command* and ends."""
            ran = run_codex(
                argv[: argv.index('--')], cwd, env | trust, _run(command.format(origin))
            )
            said.append(str(ran.requests[-1]['input'][-1]['output']))
            return ran.done

        monkeypatch.setattr(builder_steps, 'run_cli', run_cli)
        source, out = f'{origin}/team/project.git', str(tmp_path / 'out')
        options = ['--agent', 'codex', '--headless', '--mode', 'docker', '--out', out]
        monkeypatch.setattr('sys.argv', ['deepgym', 'build', source, *options])
        with pytest.raises(SystemExit) as ended:
            main()

    assert ended.value.code == 2 and refusal in said[0]
    assert [request for request in seen if request.startswith('POST') or '%2F' in request] == []
    reason, last_said, *following = capsys.readouterr().err.splitlines()[-4:]
    more = 'If the gym needs more, download the source yourself and give the build the folder.'
    assert reason.endswith(f' {reads_only(source)} {more}')
    assert last_said == 'The agent said last: Done.'
    assert f' deepgym build {source} --agent codex ' in following[-1]
