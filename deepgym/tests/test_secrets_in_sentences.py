"""In the middle of a line a value after a name is most often a variable, a type or a word, and a
recorded run has to read as it was written. So only a random key is hidden there, and only under a
name for one. Every value here is made up."""

import pytest

from deepgym.random_keys import random_key
from deepgym.secret_finding import found_in, secret_values
from tests.made_up_credentials import KINDS, NAMES, SERVICES, values

KEY = 'q7kz3mvn2xw8trp4lbd6'
FORMS = [
    'could not read {n} = {v} from the profile',
    '- case_1: the file says {n} = {v}\n  input: 1',
    'The file says {n} = {v}. Then it ends.',
    'Login failed for user: app, {n}: {v}, host: db',
    'db: {{{n}: {v}, user: app}}',
]


@pytest.mark.parametrize('form', FORMS)
def test_a_random_key_is_found_under_every_name_for_one(form: str) -> None:
    names = [*NAMES, 'token', 'aws_secret_access_key', 'API key', 'secret key', 'Deploy Key']
    assert [name for name in names if secret_values([form.format(n=name, v=KEY)]) != {KEY}] == []


@pytest.mark.parametrize(
    'kind,share',
    {
        'AWS secret': 0.99,
        'Azure client secret': 0.99,
        'base64 key': 0.99,
        'base64url key': 0.99,
        'hex key of 32': 0.99,
        'hex key of 64': 0.99,
        'UUID': 0.99,
        'webhook secret': 0.98,
        'letters and digits': 0.95,
        'password of 24': 0.98,
        'password of 12': 0.87,
        'Azure DevOps token': 0.99,
        'one-time secret': 0.94,
        'licence key': 0.92,
        'Ethereum key': 0.99,
    }.items(),
)
def test_most_of_what_is_random_is_found(kind: str, share: float) -> None:
    make = KINDS[kind] if kind in KINDS else SERVICES[kind][0]
    keys = [*values(kind, make, 1000)]
    found = [key for key in keys if secret_values([f'the file says token = {key} and more'])]
    assert len(found) >= share * len(keys)


@pytest.mark.parametrize(
    'line',
    [
        "const token = authHeader && authHeader.split(' ')[1];",
        "const credentials = username + ':' + password;",
        'const jwtSecret = isProduction ? prodSecret : devSecret;',
        'for (let token = lexer.next(); token; token = lexer.next()) {}',
        'return { auth: isLoggedIn2FA, token };',
        'export type ResetPassword = StartResultV2 | ResetPasswordStateV2;',
        'token = lookahead if lookahead else None',
        'def sign(private_key: Ed25519PrivateKey, message: bytes) -> bytes:',
        'def exchange(private_key: x25519.X25519PrivateKey, slow: bool) -> bytes:',
        'def load(auth: ec.SECP256R1, token: OAuth2Token) -> None:',
        'if ready: token = tokens.v2_next; go(token)',
        'uint64_t seed = 1, secret = 0x1F2E3D4C5B6A7988ULL;',
        'address token = 0x7Ab3C9d2E4f6081b5D7a9C3e2F4b6D8a0C1e3F5b; pay(token);',
        'UPDATE users SET password = encrypted WHERE id = 7;',
        'In this grammar, token = identifier | number | operator.',
        'Unexpected token: IDENTIFIER_2 at line 3.',
        'Auth: SAML2.0/OIDC, audit: on',
        'password: at-least-8-characters, required',
        'Total tokens: 12,345,678 in 3 runs.',
        'the token_ttl = 1h30m20s is short',
        'Copy the deploy key: ~/.ssh/id_ed25519.pub to the server.',
        # A key of data, and one that everybody may know.
        'Primary key: 7f3a9b1c-11ef-4a2b-9c3d-0f1e2d3c4b5a, sort key: 9f2c4e7a1b3d5f60, rows: 12',
        'The cache key: v2-9f2c4e7a1b3d5f60, restored in 3 s.',
        'the row with key = 9f2c4e7a1b3d5f60 is gone',
        'public_key = 04a1b2c3d4e5f60718293a4b5c6d7e8f, private_key = unknown',
    ],
)
def test_ordinary_code_and_words_stay_as_they_are(line: str) -> None:
    assert secret_values([line]) == set()


@pytest.mark.parametrize(
    'line',
    [
        'The file says token = orchid-lantern-77 and more.',
        'Login failed for user: app, password: Orchid77, host: db',
        'It says password: sunshinecake and more',
        'It says STRIPE_KEY = q7kz3mvn2xw8trp4lbd6 and more',
        'It says token = qzKvBnXwTrLpMdGhJsYc and more',
    ],
)
def test_a_weak_password_and_a_key_of_letters_stay_readable_by_decision(line: str) -> None:
    assert secret_values([line]) == set()


@pytest.mark.parametrize(
    'name',
    'Ed25519PrivateKey MLDSA44Ed25519PublicKey ed25519.Ed25519PublicKey FlaskOAuth1App Uint8Array'
    ' isLoggedIn2FA OAuth2Token AuthMFAChallengeTOTPResponse iOSAppIDForUI resetPasswordHandlerV2'
    ' PKCS11_DEFAULT_PROMPT utf8mb4_0900_ai_ci x86_64-unknown-linux-gnu TLS_AES_256_GCM_SHA384'
    ' claude-opus-4-5-20251101 2024-12-27T03:34:08.123456Z ~/.ssh/id_ed25519.pub 10.0.0.12:8080'
    ' 0x9E3779B97F4A7C15'.split(),
)
def test_letters_and_digits_change_less_in_a_name(name: str) -> None:
    assert not random_key(name)


def test_one_read_in_pieces_is_read_again_where_it_stands_alone() -> None:
    read: set[tuple[str, bool]] = set()
    pieces = ['it says token = ', f'{KEY} and more']
    assert found_in(pieces, [(0, 1)], read=read) == set()
    assert found_in([''.join(pieces)], read=read) == {KEY}
    assert found_in([''.join(pieces)], [(0,)], read=read) == set()
