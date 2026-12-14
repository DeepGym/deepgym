"""A Claude build on Vertex gets the host's Vertex settings and the path of Google's credential
file, found where the host's Claude Code finds them. Nothing of the file is copied."""

import json
from pathlib import Path

import pytest

from tests import test_builder
from tests.test_builder import _install
from tests.test_builder_homes import _build_env, _snapshot

source = test_builder.source  # The same fixture, bound here so pytest finds it by name.
pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.

_VERTEX = {
    'CLAUDE_CODE_USE_VERTEX': '1',
    'ANTHROPIC_VERTEX_PROJECT_ID': 'a-project',
    'CLOUD_ML_REGION': 'us-east5',
}


@pytest.fixture
def vertex_host(
    bare_host: Path, tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A host whose Claude Code calls Vertex and has no Anthropic key: set up after bare_host,
    which clears every such setting."""
    _install('claude', source, 'crash', tmp_path, monkeypatch)
    monkeypatch.delenv('ANTHROPIC_API_KEY')
    for name, value in _VERTEX.items():
        monkeypatch.setenv(name, value)


def _gcloud(folder: Path, text: str = '{"type": "authorized_user"}') -> Path:
    """Google's default credential file in the gcloud config *folder*."""
    folder.mkdir(parents=True)
    path = folder / 'application_default_credentials.json'
    path.write_text(text)
    return path


@pytest.mark.usefixtures('vertex_host')
def test_a_vertex_host_builds_on_vertex(tmp_path: Path, source: Path, builds_dir: Path) -> None:
    """The host relay cannot serve Vertex; a build's CLI calls Vertex itself, with the host's
    settings and Google's default credential file in the host's home, which it only reads.
    That file holds a refresh token, which no file of the build or the workspace holds."""
    refresh = '1//' + 'Fake0Refresh1' * 4
    login = json.dumps({'type': 'authorized_user', 'refresh_token': refresh})
    found = _gcloud(tmp_path / '.config' / 'gcloud', login)
    before = _snapshot(found.parent)

    env = _build_env('claude', source, tmp_path)

    assert {name: env.get(name) for name in _VERTEX} == _VERTEX
    assert env['GOOGLE_APPLICATION_CREDENTIALS'] == str(found)
    assert not {'ANTHROPIC_API_KEY', 'ANTHROPIC_AUTH_TOKEN', 'CLAUDE_CODE_OAUTH_TOKEN'} & set(env)
    assert _snapshot(found.parent) == before
    kept = (*builds_dir.rglob('*'), *(tmp_path / 'output').rglob('*'))
    assert not [path for path in kept if path.is_file() and refresh.encode() in path.read_bytes()]


@pytest.mark.usefixtures('vertex_host')
def test_the_host_s_own_google_credential_file_comes_before_gcloud_s(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _gcloud(tmp_path / '.config' / 'gcloud')
    own = str(tmp_path / 'own.json')
    monkeypatch.setenv('GOOGLE_APPLICATION_CREDENTIALS', own)

    assert _build_env('claude', source, tmp_path)['GOOGLE_APPLICATION_CREDENTIALS'] == own


@pytest.mark.usefixtures('vertex_host')
def test_gcloud_s_folder_is_the_one_cloudsdk_config_names(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _gcloud(tmp_path / '.config' / 'gcloud')
    found = _gcloud(tmp_path / 'gcloud-config')
    monkeypatch.setenv('CLOUDSDK_CONFIG', str(found.parent))

    assert _build_env('claude', source, tmp_path)['GOOGLE_APPLICATION_CREDENTIALS'] == str(found)


@pytest.mark.usefixtures('vertex_host')
def test_a_vertex_build_gets_no_path_to_a_credential_file_that_is_not_there(
    tmp_path: Path, source: Path
) -> None:
    """With a path to no file, Google's library would stop there instead of looking on, as for
    the metadata server of a cloud machine."""
    assert 'GOOGLE_APPLICATION_CREDENTIALS' not in _build_env('claude', source, tmp_path)


@pytest.mark.usefixtures('vertex_host')
def test_a_vertex_build_gets_the_other_vertex_settings_and_certificate_files(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude Code 2.1.346 reads a region per model, a Vertex base URL, such as a gateway that
    signs the requests itself, and the certificate files it trusts for that gateway."""
    more = {
        'VERTEX_REGION_CLAUDE_4_5_SONNET': 'europe-west1',
        'ANTHROPIC_VERTEX_BASE_URL': 'https://vertex-gateway.example/v1',
        'CLAUDE_CODE_SKIP_VERTEX_AUTH': '1',
        'NODE_EXTRA_CA_CERTS': '/nonexistent/ca.pem',
        'SSL_CERT_FILE': '/nonexistent/cert.pem',
    }
    for name, value in more.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv('VERTEX_REGION_CLAUDE_3_5_HAIKU', '')  # Set to nothing: not passed.

    env = _build_env('claude', source, tmp_path)

    assert {name: env.get(name) for name in {**_VERTEX, **more}} == {**_VERTEX, **more}
    assert 'VERTEX_REGION_CLAUDE_3_5_HAIKU' not in env
