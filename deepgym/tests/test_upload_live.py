"""Files that go into a container together are as if each had gone alone.

Opt in with DEEPGYM_LIVE_PROVIDERS=docker.
"""

import pytest

from deepgym.sandboxes.docker import DockerContainer
from tests.live_providers import needs_live

pytestmark = needs_live('docker')

_FILES = {'a': b'one\n', 'new/folder/b': b'', 'group/c': bytes(range(256)) * 9, 'group/new/d': b'd'}
_HAS = 'mkdir -p /{0}/group && chgrp 7 /{0}/group && chmod 2755 /{0}/group'
_LOOK = """cd /{0}
find . | sort | xargs stat -c '%A %u:%g %s %n'
find . -type f | sort | xargs md5sum"""


@pytest.mark.parametrize('image', ['python:3.12-slim', 'python:3.12-alpine'])
def test_their_rights_and_owners_are_the_same(image: str) -> None:
    """Also in a folder that gives its own group to its files. Alpine's tar is BusyBox's."""
    box = DockerContainer(image)
    try:
        for folder in ('alone', 'together'):
            assert box.exec(_HAS.format(folder)).exit_code == 0
        for path, content in _FILES.items():
            box.upload(content, f'/alone/{path}')
        assert box.upload_together([(data, f'/together/{path}') for path, data in _FILES.items()])
        alone, together = (box.exec(_LOOK.format(name)) for name in ('alone', 'together'))
    finally:
        box.delete()

    assert alone.exit_code == 0 and '-rw-r--r-- 0:7 2304 ./group/c' in alone.output
    assert together == alone
