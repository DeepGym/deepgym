"""Run the sandbox-side CLI supervisor and fixed-destination CONNECT transport.

This file is copied into a root-only directory and runs with the standard library.
It runs the CLI under the selected account, which may be root for a Harbor task.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import math
import os
import re
import runpy
import selectors
import shlex
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import BinaryIO

# The CLI's output stream, which the host keeps whole for the trace and its events: a run
# that passes this is stopped as output_limit, its own termination reason, never an error.
# Far above a normal run's stream.
OUTPUT_LIMIT_BYTES = 256 * 1024 * 1024
# Disk room set aside for that stream before the CLI starts, so that its last events are kept
# after a command of its run filled the disk. No limit: a longer stream goes on past it. It is
# 16 times the longest stream of 24 real runs, 4 MB, and less on a small disk (_set_aside).
OUTPUT_ROOM_BYTES = 64 * 1024 * 1024
# The same for the status that ends the run: one block, more than its few short fields need.
STATUS_ROOM_BYTES = 4096
# Each provider's API host: the one destination its CLI's transport connects to, and what
# a sandbox provider's egress allowlist lets through (deepgym.cli_runtime.CLI_EGRESS_HOSTS).
PROVIDER_HOSTS = {'anthropic': 'api.anthropic.com', 'openai': 'api.openai.com'}
# Codex's reasoning levels, highest first. `ultra` is proactive delegation: Codex may start
# agents of its own unasked, and its requests ask for the model's multi-agent level, which
# can be under `max`. `persistent` is a mode, not a depth: Codex sends it to the API as
# the effort "disabled" (codex-rs/protocol/src/openai_models/reasoning_effort.rs at
# rust-v0.180.0), and its catalog gives the model a 24 hour time budget.
REASONING_EFFORTS = (
    'max',
    'ultra',
    'xhigh',
    'high',
    'medium',
    'low',
    'minimal',
    'none',
    'persistent',
)
# Context windows in tokens, for a model whose catalog entry lists no max_context_window.
# GPT-6.3 Astra's is 1,000,000 (owner, 2026-12-18); OpenAI's model page
# (developers.openai.com/api/docs/models/gpt-6.3-astra) lists 1,050,000, at most 922,000
# of it input. Codex 0.180.0's catalog lists 872,000 for it, the most that CLI allows.
CONTEXT_WINDOWS = {'gpt-6.3-astra': 1_000_000}
# With no wall deadline, the supervisor loses the credential-bearing CLI, as provider_error, when
# its host goes this many seconds without a poll. Four 30s transport windows leave room for a
# slow poll without limiting a live episode.
UNPOLLED_S = 120
# What Codex takes as its task on the command line, but not as it is from stdin: nothing to read,
# a byte order mark at the start, and bytes that are no UTF-8.
_NOT_FROM_STDIN = re.compile(r'\s*\Z|\ufeff|.*[\ud800-\udfff]', re.DOTALL)
# Stands for :func:`_init` in the command line that the host writes for the CLI.
INIT = 'deepgym-init'
_LOOPBACK_NO_PROXY = 'localhost,localhost.,127.0.0.1,::1,[::1],0:0:0:0:0:0:0:1,[0:0:0:0:0:0:0:1]'
# Bash lets nobody set these and takes over no IFS, and Claude Code sets GIT_EDITOR itself.
_LEFT_OUT = ('BASHOPTS', 'BASH_VERSINFO', 'EUID', 'PPID', 'SHELLOPTS', 'UID', 'IFS', 'GIT_EDITOR')


def public_addresses(host: str) -> list[tuple[int, tuple]]:
    """Resolve an API name once; refuse any non-public answer before connecting.

    Args:
        host: The fixed provider API hostname.

    Returns:
        Numeric socket addresses, without a second DNS lookup.

    Raises:
        ValueError: If DNS returns a private, loopback, or otherwise reserved address.
    """
    addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    resolved = [ipaddress.ip_address(row[4][0]) for row in addresses]
    if not addresses or any(not address.is_global or address.is_multicast for address in resolved):
        raise ValueError('Provider API resolved to a non-public address')
    return [(row[0], row[4]) for row in addresses]


def _copy(left: socket.socket, right: socket.socket) -> None:
    with selectors.DefaultSelector() as selector:
        selector.register(left, selectors.EVENT_READ, right)
        selector.register(right, selectors.EVENT_READ, left)
        while True:
            ready = selector.select()
            for key, _ in ready:
                data = key.fileobj.recv(65536)
                if not data:
                    return
                key.data.sendall(data)


def _proxy_handler(host: str) -> type[socketserver.BaseRequestHandler]:
    class Connect(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            self.request.settimeout(15)
            header = b''
            try:
                while b'\r\n\r\n' not in header and len(header) <= 8192:
                    part = self.request.recv(1)
                    if not part:
                        return
                    header += part
                first = header.split(b'\r\n', 1)[0].decode('ascii')
                if b'\r\n\r\n' not in header or first not in (
                    f'CONNECT {host}:443 HTTP/1.1',
                    f'CONNECT {host}:443 HTTP/1.0',
                ):
                    self.request.sendall(b'HTTP/1.1 403 Forbidden\r\n\r\n')
                    return
                addresses = public_addresses(host)
                family, address = addresses[0]
                with socket.socket(family, socket.SOCK_STREAM) as upstream:
                    upstream.settimeout(30)
                    upstream.connect(address)
                    self.request.sendall(b'HTTP/1.1 200 Connection Established\r\n\r\n')
                    _copy(self.request, upstream)
            except (OSError, ValueError, UnicodeError):
                return

    return Connect


def _take_many(server: socketserver.TCPServer) -> None:
    """Let as many calls wait at *server* as the system allows, not socketserver's five: the helpers
    of an agent all call at once. Each is answered in a thread that ends with this process."""
    server.daemon_threads = True
    server.socket.listen(socket.SOMAXCONN)


def _bridge(directory: Path) -> None:
    class Forward(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as upstream:
                    upstream.connect(str(directory / 'proxy.sock'))
                    _copy(self.request, upstream)
            except OSError:
                return

    with socketserver.ThreadingTCPServer(('127.0.0.1', 0), Forward) as server:
        _take_many(server)
        (directory / 'port.part').write_text(str(server.server_address[1]))
        (directory / 'port.part').replace(directory / 'port')  # whole when it appears
        server.serve_forever()


def _detach(directory: Path) -> None:
    """Take the lock that marks the supervisor alive, then let the launch command return.

    The host reads a free lock with no status as a dead supervisor. So the lock is held
    before the launcher returns and until this process ends: the kernel releases it
    however that happens. The processes the supervisor starts do not inherit it.
    """
    # Unix only, like the sandbox this runs in. The host imports this module too, for
    # PROVIDER_HOSTS, and may have no fcntl (Windows).
    import fcntl

    lock = os.open(directory / 'alive', os.O_CREAT | os.O_WRONLY, 0o600)
    fcntl.flock(lock, fcntl.LOCK_EX)
    if os.fork():
        os._exit(0)
    os.setsid()


def _adopt_descendants() -> None:
    """Have Linux reparent even detached CLI descendants to this supervisor."""
    import ctypes

    pr_set_child_subreaper = 36
    if ctypes.CDLL(None, use_errno=True).prctl(pr_set_child_subreaper, 1, 0, 0, 0):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


def _set_aside(output: BinaryIO) -> None:
    """Keep disk room for *output*, up to a sixteenth of what is free, so that the run's own
    work has the rest. Its size stays as it is, since the host reads the file up to there.

    A disk or an image that can't do this leaves the run as it is, without the room.
    """
    try:
        import ctypes

        reserve = ctypes.CDLL(None).fallocate
    except (ImportError, AttributeError, OSError):  # a small or static Python, or no Linux
        return
    reserve.argtypes = ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64
    disk = os.fstatvfs(output.fileno())
    falloc_fl_keep_size = 1
    room = min(OUTPUT_ROOM_BYTES, disk.f_bavail * disk.f_frsize // 16)
    reserve(output.fileno(), falloc_fl_keep_size, 0, room)


def _stop_descendants() -> None:
    """Reap the remaining children after the CLI and its transport have exited.

    Only our direct unreaped children are signalled. They cannot have their PIDs
    recycled before waitpid. A killed parent can leave new children for the next pass.
    """
    children = Path('/proc/thread-self/children')
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid:
            continue
        for child in children.read_text().split():
            try:
                os.kill(int(child), signal.SIGKILL)
            except ProcessLookupError:
                pass


def _reap_orphan(*ours: subprocess.Popen) -> bool:
    """Reap one child that has ended, and say whether there was one.

    Whatever a command of the CLI leaves becomes our child. Once it has ended, it still counts
    toward the sandbox's limits on processes and namespaces until it is reaped. ``waitid`` only
    looks here, so that each of *ours* is reaped by its own ``Popen``, which keeps its exit code.
    Once one of them is, its number can be another child's.
    """
    ended = os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    if ended is None:
        return False
    for process in ours:
        if process.pid == ended.si_pid and process.returncode is None:
            process.poll()
            return True
    os.waitpid(ended.si_pid, 0)
    return True


def _init(command: list[str]) -> None:
    """Be process 1 of the CLI's own process namespace: start the CLI with *command* and reap what
    its commands leave, which no CLI does. It is root's, so the agent can't end it. Once the CLI has
    ended this does too, and the kernel then ends every process of the namespace."""
    # What this process was given, byte for byte: without a locale Python adds LC_CTYPE to its own.
    given = Path('/proc/self/environ').read_bytes().split(b'\0')
    cli = subprocess.Popen(command, env=dict(each.split(b'=', 1) for each in given if each))
    while True:
        pid, status = os.waitpid(-1, 0)
        if pid == cli.pid:
            # As a shell reports it, for no process 1 can end itself by a signal.
            os._exit(os.WEXITSTATUS(status) if os.WIFEXITED(status) else 128 + os.WTERMSIG(status))


def _supervise(directory: Path) -> None:
    config = json.loads((directory / 'request.json').read_text())
    # A host relay run: its CLI calls the endpoint relay.py serves (_cli_relay_worker.py).
    relay = config.get('relay') and runpy.run_path(str(directory / 'relay.py'))
    protect = config.get('protect') and runpy.run_path(str(directory / '_cli_protect.py'))
    if INIT in config['prefix']:  # by path: the CLI's PATH can name folders of the agent's
        at = config['prefix'].index(INIT)
        config['prefix'][at : at + 1] = [sys.executable, '-I', __file__, 'init']
    host = PROVIDER_HOSTS[config['provider']]
    started = time.monotonic()
    deadline = math.inf if config['timeout'] is None else started + config['timeout']
    bridge = None
    process = None
    transport = relay['handler'](directory, config['relay']) if relay else _proxy_handler(host)
    server = socketserver.ThreadingUnixStreamServer(str(directory / 'proxy.sock'), transport)
    _take_many(server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    status = {'exit_code': -1, 'stop_reason': None}
    temporary = directory / 'status'  # no name that clearing up temporary files looks for
    try:
        # The request holds the provider key. From here the key is in this process and in
        # the CLI's environment only, never in a file: the file stays, emptied, because its
        # modification time is how the host shows it is still polling (see _stop_reason).
        (directory / 'request.json').write_bytes(b'')
        with contextlib.suppress(OSError):  # a disk that is full already
            temporary.write_bytes(b' ' * STATUS_ROOM_BYTES)  # JSON may end in spaces
        if config.get('vm_context'):
            _adopt_descendants()
        status['stop_reason'] = _stop_reason(directory, deadline)
        if status['stop_reason'] is not None:
            return
        if protect:  # the CLI then runs from a copy only root can read
            protect['protect'](config, directory)
        if config.get('supported_version') is not None:
            _check_version(config, status, deadline)
            if status.get('version_error'):
                return
        if config.get('codex_maximum_effort'):
            try:
                status['reasoning_effort'] = _codex_maximum(config)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                status['version_error'] = f'Cannot resolve Codex maximum effort: {exc}'
                return
        bridge = subprocess.Popen(
            [*config['namespace'], sys.executable, '-I', __file__, 'bridge', str(directory)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        launched = time.monotonic()  # the bridge's 10 s count from here, not the copy before it
        while not (directory / 'port').exists():
            status['stop_reason'] = _stop_reason(directory, deadline)
            if status['stop_reason'] is not None:
                return
            if bridge.poll() is not None or time.monotonic() - launched > 10:
                raise RuntimeError('Could not start the isolated provider proxy')
            time.sleep(0.01)
        port = (directory / 'port').read_text()
        proxied = ('HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy')
        environment = dict(config['env'])
        if config['namespace']:
            environment.update(dict.fromkeys(proxied, f'http://127.0.0.1:{port}'))
        environment.update(dict.fromkeys(('NO_PROXY', 'no_proxy'), _LOOPBACK_NO_PROXY))
        argv = config['argv']
        if relay:  # its CLI calls the relay's endpoint on that port, through no proxy
            argv, environment = relay['with_port'](config, port)
        if config.get('protect'):  # the command line starts the CLI itself
            _give_commands(config, argv, environment)
        with _stdin(directory, config, argv) as stdin, (directory / 'output').open('wb') as output:
            _set_aside(output)
            status['stop_reason'] = _stop_reason(directory, deadline)
            if status['stop_reason'] is not None:
                return
            process = subprocess.Popen(
                [*config['prefix'], *argv],
                cwd=config['cwd'],
                env=environment,
                stdin=stdin,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            while process.poll() is None:
                status['stop_reason'] = _stop_reason(directory, deadline)
                if status['stop_reason'] is not None:
                    break
                if output.tell() > OUTPUT_LIMIT_BYTES:
                    status['stop_reason'] = 'output_limit'
                    break
                # One at a time, so that many of them put off none of the looks above.
                if not (config.get('vm_context') and _reap_orphan(process, bridge)):
                    time.sleep(0.02)
    except Exception as exc:
        status['error'] = str(exc)
    finally:
        if process is not None:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            status['exit_code'] = process.wait(timeout=10)
        if bridge is not None:
            if bridge.poll() is None:
                os.killpg(bridge.pid, signal.SIGKILL)
            bridge.wait(timeout=10)
        server.shutdown()
        server.server_close()
        if config.get('vm_context'):
            _stop_descendants()
            status['tree_stopped'] = True
        # In place, in the room set aside, or anew if the run's own work deleted the file.
        with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT, 0o600), 'wb') as kept:
            kept.write(json.dumps(status).encode())
        temporary.replace(directory / 'status.json')


def _stdin(directory: Path, config: dict, argv: list[str]) -> BinaryIO:
    """Open what the CLI reads as its stdin: the task, which this takes off the end of *argv*.

    Linux starts no program with an argument of 128 KiB or more. And in the command line each word
    of the task would name the CLI to a command that ends processes by such a word. The file is off
    the disk before the CLI starts. Only an agent's own request, which names the version it
    supports, is known to end with the task.
    """
    ours = config.get('supported_version') is not None and argv[-2:-1] == ['--']
    if ours and not _NOT_FROM_STDIN.match(argv[-1]):
        path, task = directory / 'task', argv[-1].encode()
        with contextlib.suppress(OSError):  # on a full disk a usual task still fits the command
            try:
                path.write_bytes(task)
                stdin = path.open('rb')
            finally:  # the part that was written would take the last room
                path.unlink()
            argv[-2:] = ['--', '-'] if config['provider'] == 'openai' else []
            return stdin
    return open(os.devnull, 'rb')


def _give_commands(config: dict, argv: list[str], environment: dict[str, str]) -> None:
    """Hand what the image sets to the commands that the CLI runs, by its *argv* or *environment*.

    What the run sets itself stays. The CLI gets none of the others, since a variable such as
    HTTPS_PROXY, TMPDIR or CLAUDE_CODE_EFFORT_LEVEL would change how it works.
    """
    given = {name: value for name, value in config['image_env'].items() if name not in environment}
    if not given:
        return
    if config['provider'] == 'openai':
        values = ', '.join(f'{toml_string(name)} = {toml_string(given[name])}' for name in given)
        end = argv.index('--') if '--' in argv else len(argv)
        argv[end:end] = ['--config', f'shell_environment_policy.set={{{values}}}']
        return
    # Claude Code runs this file in the shell of each command, right before it. Its last line always
    # succeeds, so no command depends on a name that bash refuses, such as GROUPS.
    script = Path(config['program_dir'], 'image-env')
    script.write_text(
        ''.join(
            f'export {name}={shlex.quote(value)}\n'
            for name, value in given.items()
            if name.isascii() and name.isidentifier() and name not in _LEFT_OUT
        )
        + 'true\n',
        encoding='utf-8',
    )
    script.chmod(0o644)
    environment['CLAUDE_ENV_FILE'] = str(script)
    # Not zsh, which it would take first: there, GID or USERNAME is no plain variable.
    environment['CLAUDE_CODE_SHELL'] = '/bin/bash'


def toml_string(text: str) -> str:
    """Write *text* as a TOML string. It keeps each character outside the Basic Multilingual Plane
    as it is: TOML refuses the surrogate pair JSON would write for it, and Codex then exits. TOML
    also refuses DEL (U+007F) as it is, which JSON keeps, so it is escaped."""
    return json.dumps(text, ensure_ascii=False).replace('\x7f', '\\u007f')


def parse_cli_version(output: str) -> str | None:
    """Extract one unambiguous stable x.y.z release from a CLI version banner.

    Args:
        output: stdout from claude --version or codex --version.

    Returns:
        The release, or None for missing, malformed, or ambiguous banners.
    """
    versions = [
        word
        for word in output.split()
        if len(word.split('.')) == 3
        and all(part.isascii() and part.isdecimal() for part in word.split('.'))
    ]
    return versions[0] if len(versions) == 1 else None


def _check_version(config: dict, status: dict, deadline: float) -> None:
    command = config.get('command', config['argv'][0])  # as the request named it (_cli_protect)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        status['stop_reason'] = 'time_budget'
        status['version_error'] = 'Wall budget exhausted before CLI version check'
        return
    failure = None
    banner = ''
    try:
        observed = subprocess.run(
            [*config['prefix'], config['argv'][0], '--version'],
            cwd=config['cwd'],
            env=config['version_env'],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=min(10, remaining),
            check=False,
        )
        banner = observed.stdout.strip()
        version = parse_cli_version(banner)
        if observed.returncode in (126, 127):
            failure = 'executable or interpreter is missing or not executable on the agent PATH'
        elif observed.returncode != 0:
            failure = f'version command exited with code {observed.returncode}'
    except OSError:
        version = None
        failure = 'executable or interpreter could not be started on the agent PATH'
    except subprocess.TimeoutExpired:
        version = None
        failure = 'version command timed out'
        if time.monotonic() >= deadline:
            status['stop_reason'] = 'time_budget'
    status['cli_version'] = version
    if failure:
        status['version_error'] = (
            f'Cannot start {command}: {failure}. {_rebuild(config)} and ensure its root-owned '
            'Node interpreter is executable on the same unprivileged PATH (for example '
            '/usr/local/bin/node); do not load interactive nvm profiles.'
        )
    elif version is None:
        status['version_error'] = (
            f'Unsupported {command} in the sandbox: `{command} --version` printed {banner!r}, '
            f'which is not one x.y.z release. {_accepted(command, config)}'
        )
    elif not cli_version_supported(version, config['supported_version']):
        status['version_error'] = (
            f'Unsupported {command} {version} in the sandbox. {_accepted(command, config)}'
        )


def _rebuild(config: dict) -> str:
    return (
        f'Rebuild the sandbox image with `{config["install_command"]}` '
        '(deepgym.agents.cli_install_command() returns the command for both CLIs)'
    )


def _accepted(command: str, config: dict) -> str:
    tested = config['supported_version']
    major, minor, _ = map(int, tested.split('.'))
    # The first release cli_version_supported refuses for being a new line.
    end = f'{major + 1}.0.0' if major else f'0.{minor + 1}.0'
    return (
        f'This DeepGym release was tested with {command} {tested} and accepts {tested} or '
        f'later, below {end}. {_rebuild(config)}, or use a DeepGym release tested with the '
        'version the sandbox has.'
    )


def cli_version_supported(version: str | None, tested: str) -> bool:
    """Whether *version* is *tested* or a later compatible release, which keeps the flags
    and stream events the adapters use: the same major version, or below 1.0 the same
    minor version, since there a minor release may break them."""
    if version is None:
        return False
    have, want = (tuple(map(int, release.split('.'))) for release in (version, tested))
    line = 1 if want[0] else 2
    return have[:line] == want[:line] and have >= want


def _codex_maximum(config: dict) -> str:
    """Start Codex at the top reasoning level and the largest context window its bundled
    catalogue lists for the model, read before any access to provider credentials, and
    return the level.

    Unless told, Codex uses a smaller window (272,000 of 872,000 for gpt-6.3-astra in
    0.180.0). A model whose entry lists none gets one from CONTEXT_WINDOWS, or keeps the
    CLI's own.
    """
    args = config['argv']
    model = args[args.index('--model') + 1]
    # Both the version check and this local metadata query have a 10s setup deadline.
    raw = subprocess.check_output(
        [*config['prefix'], args[0], 'debug', 'models', '--bundled'],
        cwd=config['cwd'],
        env=config['version_env'],
        timeout=10,
    )
    for row in json.loads(raw)['models']:
        if row['slug'] == model:
            supported = [level['effort'] for level in row['supported_reasoning_levels']]
            if set(supported).difference(REASONING_EFFORTS):
                raise ValueError(f'unknown reasoning levels for {model}: {supported!r}')
            for level in REASONING_EFFORTS:
                if level in supported:
                    settings = ['--effort', level]
                    window = row.get('max_context_window') or CONTEXT_WINDOWS.get(model)
                    if window:
                        settings += ['--config', f'model_context_window={window}']
                    index = args.index('--')
                    args[index:index] = settings
                    return level
    raise ValueError(f'no supported effort declared for {model}')


def _stop_reason(directory: Path, deadline: float) -> str | None:
    marker = directory / 'stop'
    if marker.exists():
        return marker.read_text()
    polled = directory / 'request.json'  # touched by every poll
    if math.isinf(deadline) and time.time() - polled.stat().st_mtime > UNPOLLED_S:
        return 'provider_error'
    return 'time_budget' if time.monotonic() >= deadline else None


if __name__ == '__main__':
    operation, target, *rest = sys.argv[1:]
    if operation == 'init':
        _init([target, *rest])
    elif operation == 'bridge':
        _bridge(Path(target))
    else:
        _detach(Path(target))
        _supervise(Path(target))
