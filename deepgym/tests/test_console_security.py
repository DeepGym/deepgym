"""Tests that other websites can't drive the console: token, same-origin writes, JSON, hosts."""

import base64
import hashlib
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym.console import app as console_app
from deepgym.console.app import create_app
from deepgym.console.security import TOKEN_HEADER
from tests.console_client import TOKEN, make_client

RUN = {'environments': ['fizzbuzz'], 'mode': 'local'}


@pytest.fixture()
def built_ui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A stand-in static export with an index and a sub-page."""
    static = tmp_path / 'static'
    (static / 'runs').mkdir(parents=True)
    index_html = '<html><head><title>c</title></head><body>console</body></html>'
    (static / 'index.html').write_text(index_html)
    (static / 'runs' / 'index.html').write_text('<html><head></head><body>runs</body></html>')
    (static / 'app.js').write_text('console.log(1)')
    monkeypatch.setattr(console_app, 'STATIC_DIR', static)
    return static


@pytest.mark.parametrize('headers', [{}, {TOKEN_HEADER: 'wrong'}, {TOKEN_HEADER: ''}])
def test_api_needs_the_launch_token(tmp_path: Path, headers: dict) -> None:
    client = TestClient(create_app(tmp_path / 'c.db', tmp_path / 'qa', token=TOKEN))
    refused = client.get('/api/qa', headers=headers)
    assert refused.status_code == 403
    # The UI shows this text as it is, so it names no part of the app.
    assert refused.json() == {'detail': f'Missing or wrong {TOKEN_HEADER}; reload the page.'}
    assert client.post('/api/runs', json=RUN, headers=headers).status_code == 403


def test_cross_origin_writes_are_refused(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    response = client.post('/api/runs', json=RUN, headers={'Origin': 'https://evil.example'})
    assert response.status_code == 403
    assert (
        client.delete(
            '/api/sandboxes/docker/deepgym-ab12', headers={'Origin': 'https://evil.example'}
        ).status_code
        == 403
    )
    assert client.get('/api/runs').json() == {'runs': [], 'total': 0}


def test_same_origin_writes_pass(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    response = client.post('/api/runs', json=RUN, headers={'Origin': 'http://testserver'})
    assert response.status_code == 202


@pytest.mark.parametrize('content_type', ['text/plain', 'application/x-www-form-urlencoded', ''])
def test_writes_must_be_json(tmp_path: Path, content_type: str) -> None:
    response = make_client(tmp_path).post(
        '/api/runs',
        content=b'{"environments": ["fizzbuzz"]}',
        headers={'Content-Type': content_type},
    )
    assert response.status_code == 415


def test_html_carries_the_token(tmp_path: Path, built_ui: Path) -> None:
    client = TestClient(create_app(tmp_path / 'c.db', tmp_path / 'qa', token=TOKEN))

    index = client.get('/')
    page = client.get('/runs/')

    assert f'<meta name="deepgym-token" content="{TOKEN}"/></head>' in index.text
    assert 'runs' in page.text and TOKEN in page.text
    assert index.headers['cache-control'] == 'no-store'
    assert client.get('/app.js').text == 'console.log(1)'


def test_api_reference_sends_the_token_with_the_calls_tried_from_it(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / 'c.db', tmp_path / 'qa', token=TOKEN))

    page = client.get('/docs')

    # The page's script reads the tag: without either one, every call tried from it is a 403.
    assert f'<meta name="deepgym-token" content="{TOKEN}"/></head>' in page.text
    assert f"headers['{TOKEN_HEADER}'] = document.querySelector('meta[name=" in page.text
    # The curl box shows a call as it was before the token went on: a copied command holds none.
    assert 'showMutatedRequest: false' in page.text
    assert page.headers['cache-control'] == 'no-store'


def test_api_reference_runs_only_its_own_script_and_this_servers_files(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / 'c.db', tmp_path / 'qa', token=TOKEN))
    release = r'/docs/swagger-ui-\d+\.\d+\.\d+'
    pin = r'" integrity="sha384-[A-Za-z0-9+/]{64}">'
    link = '<link rel="stylesheet"'

    page = client.get('/docs')
    rules = page.headers['content-security-policy'].split('; ')

    # The page holds the token, so it runs its own script and this server's, and no other.
    assert len(re.findall(rf'<script src="{release}/swagger-ui-bundle\.js{pin}', page.text)) == 1
    assert len(re.findall(rf'{link} href="{release}/swagger-ui\.css{pin}', page.text)) == 1
    [setup] = re.findall(r'<script>(.*?)</script>', page.text, re.DOTALL)
    assert (page.text.count('<script'), page.text.count(link)) == (2, 1)
    setup_hash = base64.b64encode(hashlib.sha256(setup.encode()).digest()).decode()
    assert dict(rule.split(' ', 1) for rule in rules) == {
        'default-src': "'none'",
        'script-src': f"'self' 'sha256-{setup_hash}'",
        'style-src': "'self'",
        'img-src': "'self' data:",
        'connect-src': "'self'",
        'base-uri': "'none'",
        'form-action': "'none'",
        'frame-ancestors': "'none'",
    }
    # FastAPI's ReDoc page loads an unpinned script into this origin, so it is not served.
    assert client.get('/redoc').status_code == 404


def test_api_reference_works_with_no_network(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / 'c.db', tmp_path / 'qa', token=TOKEN))

    page = client.get('/docs')
    loaded = re.findall(r'(?:href|src)="([^"]+)" integrity="([^"]+)"', page.text)
    served = [client.get(url) for url, _ in loaded]

    # No URL on the page names a host, so every file it loads is this server's own.
    assert '//' not in page.text
    # A browser takes a pinned file only if its bytes hash to the pin: these are the two
    # files of the Swagger UI release the pins name, unchanged.
    assert [
        f'sha384-{base64.b64encode(hashlib.sha384(file.content).digest()).decode()}'
        for file in served
    ] == [pin for _, pin in loaded]
    style, script = (file.headers['content-type'].split(';')[0] for file in served)
    assert style == 'text/css'
    assert script.endswith('/javascript')


def test_swagger_ui_is_served_with_its_license_and_notices(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / 'c.db', tmp_path / 'qa', token=TOKEN))
    [script] = re.findall(r'<script src="([^"]+)"', client.get('/docs').text)
    release = script.rpartition('/')[0]

    bundle = client.get(script).text
    terms, notice, bundled = (
        client.get(f'{release}/{name}').text
        for name in ('LICENSE', 'NOTICE', 'swagger-ui-bundle.js.LICENSE.txt')
    )

    assert 'Apache License' in terms
    assert 'SmartBear Software' in notice
    # The bundle's first line sends its reader to this file for the code packed into it.
    assert bundle.startswith('/*! For license information please see swagger-ui-bundle.js.LICENSE')
    assert 'MIT' in bundled


def test_no_page_may_be_shown_in_a_frame(tmp_path: Path) -> None:
    ui = tmp_path / 'my-ui'
    (ui / 'runs').mkdir(parents=True)
    for name in ('index.html', 'runs/index.html', '404.html', 'PAGE.HTM'):
        (ui / name).write_text('<html><head></head></html>')
    client = TestClient(create_app(tmp_path / 'c.db', tmp_path / 'qa', token=TOKEN, static_dir=ui))

    pages = [client.get(path) for path in ('/', '/runs/', '/nope/', '/PAGE.HTM', '/docs')]

    # A framed page can be made to act on clicks meant for the site around it. The policy
    # rule forbids every frame, and X-Frame-Options says the same to a browser without it.
    assert [page.status_code for page in pages] == [200, 200, 404, 200, 200]
    # The frame rule is the policy's first: a browser keeps the first rule of a kind.
    assert [
        (page.headers['content-security-policy'].split('; ')[0], page.headers['x-frame-options'])
        for page in pages
    ] == [("frame-ancestors 'none'", 'DENY')] * 5


def test_openapi_names_the_token_header_on_every_api_route(tmp_path: Path) -> None:
    schema = TestClient(create_app(tmp_path / 'c.db', tmp_path / 'qa')).get('/openapi.json').json()

    scheme = schema['components']['securitySchemes']['LaunchToken']
    assert (scheme['type'], scheme['in'], scheme['name']) == ('apiKey', 'header', TOKEN_HEADER)
    unmarked = [
        f'{method} {path}'
        for path, operations in schema['paths'].items()
        for method, operation in operations.items()
        if operation.get('security') != [{'LaunchToken': []}]
    ]
    assert unmarked == []


def test_serves_a_ui_dir_in_place_of_the_bundled_ui(tmp_path: Path, built_ui: Path) -> None:
    ui = tmp_path / 'my-ui'
    (ui / 'runs').mkdir(parents=True)
    (ui / 'index.html').write_text('<html><head></head><body>mine</body></html>')
    (ui / 'runs' / 'index.html').write_text('<html><head></head><body>my runs</body></html>')
    default = TestClient(create_app(tmp_path / 'a.db', tmp_path / 'qa', token=TOKEN))
    client = TestClient(create_app(tmp_path / 'b.db', tmp_path / 'qa', token=TOKEN, static_dir=ui))

    index = client.get('/')
    page = client.get('/runs/')

    assert 'console' in default.get('/').text
    assert 'mine' in index.text and 'console' not in index.text
    assert f'<meta name="deepgym-token" content="{TOKEN}"/></head>' in index.text
    assert 'my runs' in page.text and TOKEN in page.text
    assert index.headers['cache-control'] == 'no-store'
    assert client.get('/api/qa').status_code == 403
    assert client.get('/api/qa', headers={TOKEN_HEADER: TOKEN}).status_code == 200


def test_ui_dir_404_page_and_uppercase_html_carry_the_token(tmp_path: Path) -> None:
    ui = tmp_path / 'my-ui'
    ui.mkdir()
    (ui / 'index.html').write_text('<html><head></head></html>')
    (ui / '404.html').write_text('<html><head></head><body>not here</body></html>')
    (ui / 'PAGE.HTM').write_text('<HTML><HEAD></HEAD><BODY>loud</BODY></HTML>')
    (tmp_path / 'secret.txt').write_text('secret')
    (ui / 'secret.txt').symlink_to(tmp_path / 'secret.txt')
    client = TestClient(create_app(tmp_path / 'c.db', tmp_path / 'qa', token=TOKEN, static_dir=ui))
    meta = f'<meta name="deepgym-token" content="{TOKEN}"/>'

    missing = client.get('/runs/nope/')
    loud = client.get('/PAGE.HTM')
    linked_out = client.get('/secret.txt')

    assert missing.status_code == 404
    assert 'not here' in missing.text and f'{meta}</head>' in missing.text
    assert missing.headers['cache-control'] == 'no-store'
    assert f'{meta}</HEAD>' in loud.text and loud.headers['cache-control'] == 'no-store'
    assert linked_out.status_code == 404 and 'secret' not in linked_out.text


@pytest.mark.parametrize(
    ('setup', 'problem'),
    [
        ('missing', 'does not exist'),
        ('empty', 'has no index.html'),
        ('linked_out', 'has an index.html that links outside it'),
    ],
)
def test_ui_dir_needs_its_own_index_html(tmp_path: Path, setup: str, problem: str) -> None:
    ui = tmp_path / 'my-ui'
    if setup != 'missing':
        ui.mkdir()
    if setup == 'linked_out':
        (tmp_path / 'index.html').write_text('<html><head></head></html>')
        (ui / 'index.html').symlink_to(tmp_path / 'index.html')
    with pytest.raises(FileNotFoundError, match=re.escape(f'UI folder {ui} {problem}')):
        create_app(tmp_path / 'c.db', tmp_path / 'qa', static_dir=ui)


def test_each_launch_gets_a_new_token(tmp_path: Path, built_ui: Path) -> None:
    first = TestClient(create_app(tmp_path / 'a.db', tmp_path / 'qa')).get('/').text
    second = TestClient(create_app(tmp_path / 'b.db', tmp_path / 'qa')).get('/').text
    assert first != second


def test_missing_ui_explains_how_to_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(console_app, 'STATIC_DIR', tmp_path / 'static')
    response = make_client(tmp_path).get('/')
    assert response.status_code == 503
    assert 'bun run build' in response.text
    for said in (
        'pip install deepgym already includes the built UI',
        'install bun first (a separate tool that pip does not install)',
        'bun install downloads packages from the npm registry, so it needs network access',
    ):
        assert said in response.text


def test_rejects_foreign_host_headers(tmp_path: Path) -> None:
    app = create_app(tmp_path / 'c.db', tmp_path / 'qa', allowed_hosts=['127.0.0.1'], token=TOKEN)
    headers = {TOKEN_HEADER: TOKEN}
    assert (
        TestClient(app, base_url='http://evil.example').get('/api/qa', headers=headers).status_code
        == 400
    )
    assert (
        TestClient(app, base_url='http://127.0.0.1').get('/api/qa', headers=headers).status_code
        == 200
    )
