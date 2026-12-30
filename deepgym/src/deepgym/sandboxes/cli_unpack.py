"""Install the CLIs as ``npm install -g --prefix /usr/local`` does, without npm or Node.

Run as root with ``python3 -I -c <this file's source> registry command package version ...``;
stdlib only, so any image's Python from 3.7 on runs it. No CLI needs Node to run: each is a program
of its own, in a package for each platform that the CLI's package names. An npm that runs on an old
Node leaves that package out, or fails at the script that puts the program in place.

For x86-64 with glibc. A package is unpacked only once its checksum is right, and any failure ends
it with the reason, so the build of the image fails too.
"""

from __future__ import annotations

import base64
import glob
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from urllib.request import Request, urlopen

_PREFIX = '/usr/local'
_PLATFORM = '-linux-x64'
_IDLE_S = 60
"""How long a download may stand still."""


def _unpack(registry: str, package: str, version: str, folder: str) -> None:
    """Put *package* from *registry* in *folder*, which is new, as root's."""
    # What npm asks for too: every registry has it, and it is short.
    form = {'Accept': 'application/vnd.npm.install-v1+json, application/json;q=0.8'}
    about = Request(registry.rstrip('/') + '/' + package.replace('/', '%2f'), headers=form)
    with urlopen(about, timeout=_IDLE_S) as answer:
        versions = json.load(answer)['versions']
    if version not in versions:
        raise ValueError('this version is not there')
    dist = versions[version]['dist']
    checksum = hashlib.sha512()
    with tempfile.NamedTemporaryFile() as archive:
        with urlopen(dist['tarball'], timeout=_IDLE_S) as body:
            for part in iter(lambda: body.read(1 << 20), b''):
                checksum.update(part)
                archive.write(part)
        archive.flush()
        if 'sha512-' + base64.b64encode(checksum.digest()).decode() != dist['integrity']:
            raise ValueError('what came has another checksum')
        os.makedirs(folder)
        unpack = ['tar', '-xzf', archive.name, '-C', folder, '--strip-components', '1']
        subprocess.run([*unpack, '--no-same-owner', '--no-same-permissions'], check=True)


def install(registry: str, command: str, package: str, version: str) -> None:
    """Install *command*, which *version* of *package* gives, where npm would."""
    home = f'{_PREFIX}/lib/node_modules/{package}'
    _unpack(registry, package, version, home)
    with open(f'{home}/package.json', encoding='utf-8') as file:
        about = json.load(file)
    needed = about['optionalDependencies'].items()
    [(name, wanted)] = [(name, wanted) for name, wanted in needed if name.endswith(_PLATFORM)]
    # Codex's is another version of its own package: npm:@openai/codex@1.2.3-linux-x64
    source, _, build = wanted.replace('npm:', '').rpartition('@')
    _unpack(registry, source or name, build, f'{home}/node_modules/{name}')
    [program] = glob.glob(f'{home}/node_modules/{name}/**/{command}', recursive=True)
    starts = f'{home}/{about["bin"][command]}'
    if 'postinstall' in about.get('scripts', {}):  # it puts the program in this place
        os.replace(program, starts)
        program = starts
    os.chmod(starts, 0o755)
    os.symlink(os.path.relpath(starts, f'{_PREFIX}/bin'), f'{_PREFIX}/bin/{command}')
    subprocess.run([program, '--version'], check=True)


if __name__ == '__main__':
    os.umask(0o022)  # whatever the image sets, as each account runs the CLIs
    registry, *clis = sys.argv[1:]
    for command, package, version in zip(clis[::3], clis[1::3], clis[2::3]):
        try:
            install(registry, command, package, version)
        except Exception as exc:
            sys.exit(
                f'{package} {version} could not be installed from {registry}: {exc}. '
                "The image's Node is older than 16, so DeepGym takes the package from there "
                "itself, without npm's login. With Node 16 or newer in the image, npm does it."
            )
