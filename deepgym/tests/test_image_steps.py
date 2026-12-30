"""The steps an E2B build adds to a task image, run for real under /bin/sh with stand-in
package managers and tools: they add what a session needs with whichever manager the image
has, and refuse an image they can't ready with a reason the build's log carries."""

from __future__ import annotations

from pathlib import Path

import pytest

from deepgym.agents.versions import SUPPORTED_CLIS, cli_install_command
from deepgym.image_python import source_of
from deepgym.sandboxes import sealed_path
from deepgym.sandboxes.image_steps import (
    NODE,
    REFUSAL,
    SEAL,
    SESSION_TOOLS,
    install_clis,
    refusal,
)
from deepgym.sandboxes.protocol import TRUSTED_PATH
from tests.build_step_support import package_manager, program, run_step

# What SESSION_TOOLS checks for: each a program on PATH, or env and timeout by absolute path.
_SESSION_TOOLS = (
    'bash', 'python3', 'setpriv', 'nsenter', 'unshare', 'mount', 'setsid', 'useradd',
    'nologin', 'realpath', 'env', 'timeout',
)  # fmt: skip
_SESSION_PACKAGES = {
    'apt-get': [
        'update',
        'install -y --no-install-recommends bash coreutils mount passwd python3 util-linux',
    ],
    'apk': ['add --no-cache bash coreutils python3 shadow util-linux'],
    'dnf': ['install -y bash python3 shadow-utils util-linux'],
    'yum': ['install -y bash python3 shadow-utils util-linux'],
}


def test_steps_look_where_a_session_looks() -> None:
    """A session's root commands find programs on TRUSTED_PATH, and the E2B sandbox runs
    /usr/bin/env and /usr/bin/timeout by those paths: the checks look there too (run_step
    moves exactly these into its stand-in folder)."""
    assert f'export PATH={TRUSTED_PATH}\n' in SESSION_TOOLS
    assert f'export PATH={TRUSTED_PATH}\n' in SEAL
    assert f'export PATH={TRUSTED_PATH}\npython3 -I -c ' in install_clis()
    assert '/usr/bin/env --chdir=/ true' in SESSION_TOOLS
    assert '/usr/bin/timeout --kill-after=1 60 true' in SESSION_TOOLS


def test_an_image_with_everything_is_left_as_it_is(tmp_path: Path) -> None:
    for tool in (*_SESSION_TOOLS, 'usr-sbin-nologin'):
        program(tmp_path, tool)
    package_manager(tmp_path, 'apk', ())
    assert run_step(SESSION_TOOLS, tmp_path) == (0, '', [])
    assert not (tmp_path / 'usr-sbin-nologin').is_symlink()


def test_nologin_found_elsewhere_is_linked_where_a_session_looks(tmp_path: Path) -> None:
    """As on Alpine, which has it only in /sbin: without /usr/sbin/nologin, useradd warns
    when a session adds its accounts."""
    for tool in _SESSION_TOOLS:
        program(tmp_path, tool)
    assert run_step(SESSION_TOOLS, tmp_path)[0] == 0
    assert (tmp_path / 'usr-sbin-nologin').readlink() == tmp_path / 'nologin'


@pytest.mark.parametrize('manager', list(_SESSION_PACKAGES))
def test_missing_tools_come_from_the_image_s_package_manager(tmp_path: Path, manager: str) -> None:
    """Alpine (apk), Debian and Ubuntu (apt-get), Fedora and RHEL (dnf or yum): each gets
    what it lacks from its own manager, and the step passes once all of it is there."""
    program(tmp_path, 'bash')  # what busybox images lack is the rest
    package_manager(tmp_path, manager, _SESSION_TOOLS)
    code, output, calls = run_step(SESSION_TOOLS, tmp_path)
    assert (code, calls) == (0, [f'{manager} {args}' for args in _SESSION_PACKAGES[manager]])
    assert refusal([output]) is None


def test_the_first_manager_found_installs(tmp_path: Path) -> None:
    package_manager(tmp_path, 'apk', _SESSION_TOOLS)
    package_manager(tmp_path, 'apt-get', _SESSION_TOOLS)
    assert run_step(SESSION_TOOLS, tmp_path)[2][0] == 'apt-get update'


def test_an_image_with_no_package_manager_is_refused_with_what_it_lacks(tmp_path: Path) -> None:
    for tool in _SESSION_TOOLS:
        if tool not in ('python3', 'nologin', 'env'):
            program(tmp_path, tool)
    code, output, _ = run_step(SESSION_TOOLS, tmp_path)
    assert code == 1
    assert refusal([output]) == (
        f'{REFUSAL}it lacks python3 nologin env --chdir, '
        'with no apt-get, apk, dnf or yum to install it'
    )


def test_an_install_that_leaves_a_tool_missing_refuses_the_image(tmp_path: Path) -> None:
    package_manager(tmp_path, 'apk', tuple(tool for tool in _SESSION_TOOLS if tool != 'setpriv'))
    code, output, _ = run_step(SESSION_TOOLS, tmp_path)
    assert (code, refusal([output])) == (1, f'{REFUSAL}it still lacks setpriv')


def test_a_failed_package_update_fails_the_build_without_refusing_the_image(
    tmp_path: Path,
) -> None:
    """A network or mirror failure is no reason to call the image unusable."""
    package_manager(tmp_path, 'apt-get', _SESSION_TOOLS, fail_update=True)
    code, output, calls = run_step(SESSION_TOOLS, tmp_path)
    assert (code, calls, refusal([output])) == (100, ['apt-get update'], None)


@pytest.mark.parametrize('manager', ['apt-get', 'apk', 'dnf', 'yum'])
def test_node_comes_from_the_image_s_package_manager(tmp_path: Path, manager: str) -> None:
    package_manager(tmp_path, manager, ('npm',))
    code, _, calls = run_step(NODE, tmp_path)
    install = {'apt-get': 'install -y --no-install-recommends', 'apk': 'add --no-cache'}
    command = f'{manager} {install.get(manager, "install -y")} nodejs npm git ca-certificates'
    assert (code, calls[-1]) == (0, command)


def test_an_image_with_npm_keeps_its_node(tmp_path: Path) -> None:
    program(tmp_path, 'npm')
    package_manager(tmp_path, 'apt-get', ())
    assert run_step(NODE, tmp_path) == (0, '', [])


def test_an_image_with_no_npm_and_no_package_manager_is_refused(tmp_path: Path) -> None:
    code, output, _ = run_step(NODE, tmp_path)
    assert (code, refusal([output])) == (
        1,
        f'{REFUSAL}it lacks npm, with no apt-get, apk, dnf or yum to install it',
    )


@pytest.mark.parametrize(
    ('libc', 'node', 'npm', 'as_root', 'by_npm'),
    [
        pytest.param('glibc 2.31', 'v10.19.0', '6.14.4', 'false', False, id='Ubuntu 20.04'),
        pytest.param('glibc 2.35', 'v12.22.9', '8.5.1', 'undefined', False, id='Ubuntu 22.04'),
        pytest.param('glibc 2.31', 'v12.22.12', '7.5.2', 'undefined', False, id='Debian 11'),
        pytest.param('glibc 2.31', 'v8.17.0', '6.13.4', 'false', False, id='Node 8'),
        pytest.param('glibc 2.31', 'v14.21.3', '6.14.18', 'false', False, id='Node 14'),
        pytest.param('glibc 2.31', 'v14.21.3', '6.14.18', 'true', True, id='14, scripts as root'),
        pytest.param('glibc 2.31', 'v14.21.3', '8.19.4', 'true', False, id='14 with npm 8'),
        pytest.param('glibc 2.31', 'v12.22.12', '6.14.16', 'true', False, id='12, same npm'),
        pytest.param('glibc 2.31', 'v15.14.0', '7.7.6', 'undefined', False, id='Node 15'),
        pytest.param('', 'v14.21.3', '6.14.18', 'false', True, id='Node 14 on Alpine'),
        pytest.param('glibc 2.36', 'v16.20.2', '8.19.4', 'undefined', True, id='Node 16'),
        pytest.param('glibc 2.36', 'v18.20.4', '9.2.0', 'undefined', True, id='Debian 12'),
        pytest.param('glibc 2.39', 'v18.19.1', '9.2.0', 'undefined', True, id='Ubuntu 24.04'),
        pytest.param('glibc 2.35', 'v20.19.5', '10.8.2', 'undefined', True, id='Node 20'),
    ],
)
def test_the_clis_come_without_npm_only_where_it_fails(
    tmp_path: Path, libc: str, node: str, npm: str, as_root: str, by_npm: bool
) -> None:
    calls = tmp_path / 'calls'
    program(tmp_path, 'getconf', f'echo {libc}' if libc else 'exit 1')
    program(tmp_path, 'node', f'echo {node}')
    program(
        tmp_path,
        'npm',
        f'case "$*" in\n--version) echo {npm};;\n"config get unsafe-perm -g") echo {as_root};;\n'
        '"config get registry -g") echo https://npm.example/;;\n'
        f'*) echo "npm $*" >> {calls};;\nesac',
    )
    program(
        tmp_path,
        'python3',
        f'printf %s "$3" > {tmp_path / "source"}\nshift 3\necho "$*" >> {calls}',
    )
    for cli in ('claude', 'codex'):
        program(tmp_path, cli, f'echo {cli} $* >> {calls}')

    code, output, called = run_step(install_clis(), tmp_path)

    assert code == 0, output
    if by_npm:
        assert called == [cli_install_command(), 'claude --version', 'codex --version']
    else:
        clis = [f'{cli.command} {cli.package} {cli.version}' for cli in SUPPORTED_CLIS.values()]
        assert called == [' '.join(['https://npm.example/', *clis])]
        assert (tmp_path / 'source').read_text() == source_of('sandboxes/cli_unpack.py')


@pytest.mark.parametrize('sealed', [True, False])
def test_seal_gives_root_the_trusted_path_or_refuses_with_why(tmp_path: Path, sealed: bool) -> None:
    """It runs sealed_path's own source with --fix on every TRUSTED_PATH folder."""
    why = 'root would run what others can change: /tmp is a shared folder'
    answer = f'echo {sealed_path.SEALED}' if sealed else f"echo '{why}'; exit 1"
    program(
        tmp_path,
        'python3',
        f'printf %s "$3" > {tmp_path / "source"}\nshift 3\n'
        f'echo "python3 $*" >> {tmp_path / "calls"}\n{answer}',
    )
    code, output, calls = run_step(SEAL, tmp_path)
    assert calls == [f'python3 --fix {TRUSTED_PATH.replace(":", " ")}']
    assert (tmp_path / 'source').read_text() == Path(sealed_path.__file__).read_text()
    assert (code, refusal([output])) == ((0, None) if sealed else (1, REFUSAL + why))


def test_an_image_with_too_old_a_python_is_refused_with_the_reason(tmp_path: Path) -> None:
    """Before 3.7 it stops at the first line of sealed_path.py, with a SyntaxError."""
    program(tmp_path, 'python3', 'echo "SyntaxError: future feature annotations" >&2; exit 1')
    code, output, _ = run_step(SEAL, tmp_path)
    said = [line.strip() for line in output.splitlines()]  # as E2B logs it
    assert (code, refusal(said)) == (
        1,
        f"{REFUSAL}its python3 can't run DeepGym's files, which need Python 3.7 or newer",
    )


def test_refusal_reads_the_printed_reason_never_a_command_echoed_in_the_log() -> None:
    assert refusal(['[stdout] step 3: ' + REFUSAL + 'it lacks npm\nnext line']) == (
        REFUSAL + 'it lacks npm'
    )
    assert refusal([SESSION_TOOLS, NODE, SEAL, 'failed to run command: exit status 1']) is None
