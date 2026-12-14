"""The account the console runs as: read from its own entry, named in each page it serves."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from deepgym.console import security
from deepgym.console.account import HOME_META, USER_META, account_meta
from deepgym.console.app import create_app
from tests.console_client import TOKEN

pwd = pytest.importorskip('pwd')


def entry(home: str, user: str) -> SimpleNamespace:
    """A passwd entry with only the fields account_meta reads."""
    return SimpleNamespace(pw_dir=home, pw_name=user)


@pytest.mark.parametrize(
    ('home', 'user', 'meta'),
    [('/home/ann/', 'ann', {HOME_META: '/home/ann', USER_META: 'ann'}),
     ('/', 'svc', {USER_META: 'svc'}),
     # Names in bytes that are not UTF-8 read back with surrogates, which no page can hold.
     ('/home/\udcff', 'x\udcff', {})],
    ids=['a person', 'home at the root', 'not utf-8'],
)  # fmt: skip
def test_the_account_is_read_from_its_own_entry_not_from_home(
    monkeypatch: pytest.MonkeyPatch, home: str, user: str, meta: dict
) -> None:
    monkeypatch.setenv('HOME', '/tmp/another-home')
    monkeypatch.setattr(pwd, 'getpwuid', lambda uid: entry(home, user))

    assert account_meta() == meta


# Named here, not read from SHARED_LOGINS, so a name dropped from it fails its own case; and in
# other letter cases too, since a page hides a login in any case.
@pytest.mark.parametrize('login', ['root', 'user', 'agent', 'ROOT', 'User', 'Agent'])
def test_a_login_many_machines_share_is_left_out(
    monkeypatch: pytest.MonkeyPatch, login: str
) -> None:
    monkeypatch.setattr(pwd, 'getpwuid', lambda uid: entry(f'/home/{login}', login))

    assert account_meta() == {HOME_META: f'/home/{login}'}


def missing(uid: int) -> None:
    """No passwd entry for *uid*: as on Windows, or for a user id a container makes up."""
    raise KeyError(uid)


@pytest.mark.parametrize(
    ('environ', 'meta'),
    [({'HOME': '/home/app', 'USER': 'app'}, {HOME_META: '/home/app', USER_META: 'app'}),
     ({'USERPROFILE': 'C:\\Users\\ann', 'USERNAME': 'ann'},
      {HOME_META: 'C:\\Users\\ann', USER_META: 'ann'}),
     # A drive's root says who no one is, as `/` does.
     ({'USERPROFILE': 'C:\\', 'USERNAME': 'ann'}, {USER_META: 'ann'})],
    ids=['unix', 'windows', 'a drive'],
)  # fmt: skip
def test_an_account_without_an_entry_is_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, environ: dict[str, str], meta: dict
) -> None:
    monkeypatch.setattr(pwd, 'getpwuid', missing)
    for name in ('USERPROFILE', 'USERNAME', 'HOME', 'USER'):
        monkeypatch.delenv(name, raising=False)
    for name, value in environ.items():
        monkeypatch.setenv(name, value)

    assert account_meta() == meta


def test_every_page_names_the_account_before_the_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ui = tmp_path / 'ui'
    (ui / 'runs').mkdir(parents=True)
    for page in ('index.html', 'runs/index.html', '404.html'):
        (ui / page).write_text('<html><head></head><body>page</body></html>')
    named = {HOME_META: '/home/a "b" <c>', USER_META: 'ann'}
    monkeypatch.setattr(security, 'account_meta', lambda: named)
    client = TestClient(create_app(tmp_path / 'c.db', tmp_path / 'qa', token=TOKEN, static_dir=ui))

    tags = (
        '<meta name="deepgym-home" content="/home/a &quot;b&quot; &lt;c&gt;"/>'
        '<meta name="deepgym-user" content="ann"/>'
        f'<meta name="deepgym-token" content="{TOKEN}"/></head>'
    )
    assert tags in client.get('/').text
    assert tags in client.get('/runs/').text
    assert tags in client.get('/runs/nope/').text  # the 404 page is a page too
