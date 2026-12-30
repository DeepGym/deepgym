"""What an image sets with ENV reaches the sandboxes on E2B: the last step of a template's build
keeps it in a file, which a sandbox reads once, as it starts. For its start files, see
:mod:`tests.test_e2b_login_shell`."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import pytest

from deepgym.sandboxes.protocol import TRUSTED_PATH
from tests.e2b_exec_support import open_e2b
from tests.e2b_image_support import stub_registry  # noqa: F401

_IMAGE = {
    'PATH': '/opt/my tools:/usr/bin:/bin',
    'WORDS': 'one\ntwo\n',
    'EMPTY': '',
    'QUOTED': '"a" \\ $HOME `b` \'c\' = d',
}


def _run(command: str, files: Mapping[str, Path]) -> str:
    """Run *command* here, on *files* in place of the sandbox's, and return what it prints."""
    for path, here in files.items():
        command = command.replace(path, str(here))
    ran = subprocess.run(['/bin/bash', '-c', command], capture_output=True, text=True)
    assert ran.returncode == 0, ran.stderr
    return ran.stdout


def _environ(variables: Mapping[str, str]) -> bytes:
    return ''.join(f'{name}={value}\0' for name, value in variables.items()).encode()


@pytest.mark.usefixtures('registry')  # with it comes a stand-in for E2B's SDK
def test_a_template_keeps_what_its_image_sets_and_nothing_else(tmp_path: Path) -> None:
    from deepgym.sandboxes.e2b import image_env

    files = {
        '/proc/$$/environ': tmp_path / 'environ',
        image_env.RECORD: tmp_path / 'record',
        '/etc/profile.d': tmp_path,
    }
    e2bs = {'HOME': '/root', 'USER': 'root', 'SHLVL': '1', 'E2B_SANDBOX': 'true'}
    build_args = {'VERSION': '3', 'it is': 'odd'}
    set_there = {**_IMAGE, 'VERSION_FILE': 'v.txt'}
    files['/proc/$$/environ'].write_bytes(_environ({**e2bs, **build_args, **set_there}))

    _run(image_env.KEEP_PATH, files)
    _run(image_env.record(build_args=build_args), files)

    record = _run(image_env.READ, files).splitlines()[-1]
    assert image_env.recorded(record) == (set_there, set_there)
    assert not list(tmp_path.glob('*.sh'))


@pytest.mark.usefixtures('registry')
def test_what_is_known_of_an_image_is_kept_as_it_stands(tmp_path: Path) -> None:
    """E2B reads an ENV line with a login shell, and puts what that prints in front of its value."""
    from deepgym.sandboxes.e2b import image_env

    files = {
        '/proc/$$/environ': tmp_path / 'environ',
        image_env.RECORD: tmp_path / 'record',
        '/etc/profile.d': tmp_path,
    }
    greeted = {name: f'Welcome\n{value}' for name, value in _IMAGE.items()}
    files['/proc/$$/environ'].write_bytes(_environ({**greeted, 'OTHER': '1', 'VERSION': '3'}))
    known = [f'{name}={value}' for name, value in _IMAGE.items()]

    _run(image_env.record(known, ['VERSION']), files)

    assert files[image_env.RECORD].read_bytes() == _environ({'OTHER': '1', **_IMAGE})


@pytest.mark.usefixtures('registry')
def test_a_login_shell_of_the_build_keeps_the_images_path(tmp_path: Path) -> None:
    from deepgym.sandboxes.e2b.image_env import KEEP_PATH

    files = {'/proc/$$/environ': tmp_path / 'environ', '/etc/profile.d': tmp_path}
    files['/proc/$$/environ'].write_bytes(_environ(_IMAGE))

    _run(KEEP_PATH, files)
    (profile,) = tmp_path.glob('*.sh')

    assert _run(f'. {profile}; echo "$PATH"', files) == '/opt/my tools:/usr/bin:/bin\n'


@pytest.mark.usefixtures('registry')
def test_a_greeting_stays_out_of_the_values_that_e2b_reads(tmp_path: Path) -> None:
    """From the start of the build until its last step. Any other command still gets it, also one
    that begins as those for a value do."""
    from deepgym.sandboxes.e2b import image_env

    files = {
        '/etc/profile.d': tmp_path,
        '/etc/profile': tmp_path / 'profile',
        '/proc/$$/environ': tmp_path / 'environ',
        image_env.RECORD: tmp_path / 'record',
    }
    greeting = 'echo "Welcome \\\\ home"\n\necho Bye'
    files['/etc/profile'].write_text(greeting)
    files['/proc/$$/environ'].touch()
    # Bash reads this file before the command, as a login shell reads /etc/profile.
    (tmp_path / 'login').write_text(f'unset BASH_ENV; . {tmp_path}/profile')
    asked = ['printf "%s" "b $((1 + 1))"', 'printf "root"', 'cd "/usr" && pwd']
    asked += ['echo hi', 'printf "%s\\n" "hi" | cat', 'cd "/usr" && pwd | cat']
    answers = ['b 2', 'root', '/usr\n', 'hi\n', 'hi\n', '/usr\n']

    def say() -> list[str]:
        shell = ['env', f'BASH_ENV={tmp_path}/login', '/bin/bash', '-c']
        return [subprocess.check_output([*shell, each], text=True) for each in asked]

    greeted = [f'Welcome \\ home\nBye\n{answer}' for answer in answers]
    _run(image_env.record(), files)
    assert say() == greeted and files['/etc/profile'].read_text() == greeting
    _run(image_env.NO_GREETING, files)
    assert say() == [*answers[:3], *greeted[3:]]
    _run(image_env.record(no_greeting=True), files)
    assert say() == greeted and files['/etc/profile'].read_text() == f'{greeting}\n'


Boot = Callable[[str | None], object]


@pytest.fixture
def record(tmp_path: Path) -> Path:
    return tmp_path / 'record'


@pytest.fixture
def boot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, record: Path) -> Iterator[Boot]:
    """Boots a template whose record is the file *record*, and whose login shell has the usual
    PATH."""
    (tmp_path / 'home').mkdir()
    (tmp_path / 'home/.bash_profile').write_text(f'export PATH={TRUSTED_PATH}')
    for box, client in open_e2b(monkeypatch, tmp_path):
        from deepgym.sandboxes.e2b.image_env import READ, RECORD

        read = READ.replace(RECORD, str(record))
        monkeypatch.setattr(sys.modules[type(box).__module__], 'READ', read)
        client.kill = lambda **options: None
        yield type(box)


def test_a_command_gets_what_the_image_sets(boot: Boot, record: Path) -> None:
    record.write_bytes(_environ(_IMAGE))
    box = boot('theirs')
    record.write_bytes(_environ({'WORDS': 'changed later'}))

    seen = box.exec('printf "%s|" "$PATH" "$WORDS" "${EMPTY-unset}" "$QUOTED"').output

    path = f'{_IMAGE["PATH"]}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/sbin'
    assert seen == '|'.join([path, *list(_IMAGE.values())[1:], ''])
    assert box.image_note is None


def test_what_a_command_is_given_wins(boot: Boot, record: Path) -> None:
    record.write_bytes(_environ(_IMAGE))

    given = {'WORDS': 'mine', 'PATH': ''}
    seen = boot('theirs').exec('echo "$WORDS|$QUOTED|$PATH"', env=given).output

    assert seen == f'mine|{_IMAGE["QUOTED"]}|\n'


@pytest.mark.parametrize('template', ['theirs', None])
def test_only_a_template_of_ones_own_lacks_a_record(boot: Boot, template: str | None) -> None:
    from deepgym.sandboxes.e2b.image_env import NO_RECORD

    box = boot(template)

    assert box.exec('echo "${WORDS-unset}"').output == 'unset\n'
    assert box.image_note == (NO_RECORD if template else None)


def test_nothing_is_read_from_the_policys_own_machine(
    boot: Boot, record: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record.write_bytes(_environ(_IMAGE))
    monkeypatch.setattr(sys.modules[boot.__module__], '_POLICY_SNAPSHOTS', {'saved'})

    box = boot('saved')

    assert box.exec('echo "${WORDS-unset}"').output == 'unset\n' and box.image_note is None
