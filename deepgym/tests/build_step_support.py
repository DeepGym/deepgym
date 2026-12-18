"""Run an E2B build step for real under /bin/sh, against an image whose programs are
stand-ins in one folder."""

from __future__ import annotations

import subprocess
from pathlib import Path

from deepgym.sandboxes.protocol import TRUSTED_PATH


def program(folder: Path, name: str, body: str = 'exit 0') -> None:
    path = folder / name
    path.write_text(f'#!/bin/sh\n{body}\n')
    path.chmod(0o755)


def package_manager(
    folder: Path, name: str, installs: tuple[str, ...], fail_update: bool = False
) -> None:
    """A package manager that logs each call to ``calls`` and, on any call, adds *installs*."""
    adds = ''.join(
        f"printf '#!/bin/sh\\nexit 0\\n' > {folder / tool}; /bin/chmod 755 {folder / tool}\n"
        for tool in installs
    )
    failing = 'if [ "$1" = update ]; then exit 100; fi\n' if fail_update else ''
    program(folder, name, f'echo "{name} $*" >> {folder / "calls"}\n{failing}{adds}')


def run_step(script: str, folder: Path) -> tuple[int, str, list[str]]:
    """Run *script* as a build of an image whose programs are only those in *folder*, and
    ln as every image has: its PATH, and the env and timeout it names by absolute path, are
    moved there, and /usr/sbin/nologin is ``usr-sbin-nologin`` there. Return the exit code,
    the output and the package manager calls."""
    program(folder, 'ln', 'exec /bin/ln "$@"')
    script = script.replace(f'export PATH={TRUSTED_PATH}', f'export PATH={folder}')
    script = script.replace('/usr/bin/env --chdir', f'{folder}/env --chdir')
    script = script.replace('/usr/bin/timeout', f'{folder}/timeout')
    script = script.replace('/usr/sbin/nologin', f'{folder}/usr-sbin-nologin')
    done = subprocess.run(
        ['/bin/sh', '-c', script],
        env={'PATH': str(folder)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    calls = folder / 'calls'
    logged = calls.read_text().splitlines() if calls.exists() else []
    return done.returncode, done.stdout + done.stderr, logged
