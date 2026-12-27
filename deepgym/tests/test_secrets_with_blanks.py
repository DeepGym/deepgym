"""A quoted value with blanks in it. Under a name for a secret nearly every one is a label or a
message, in any language, so only what cannot be one is a credential. All here are made up."""

import json

import pytest

from deepgym.redaction import redact_text
from deepgym.secret_finding import secret_values


@pytest.mark.parametrize(
    'line',
    [
        # In a setting of the environment, whatever it is made of.
        'DB_PASSWORD="|plum Orbit 7 kettle|"',
        "export PGPASSWORD='|correct horse battery staple|'",
        'docker run -e SMTP_PASSWORD="|plum kettle|" app',
        # An app password, a one-time secret, and backup codes: groups of four.
        '{"app_password": "|plfk qzrw mtyo ebnv|"}',
        "app_password: '|plfk qzrw mtyo ebnv|'",
        'totp_secret = "|jbsw y3dp ehpk 3pxp|"',
        "define('WP_APP_PASSWORD', x); $wp_password = '|aB3d EfGh hIjk Kl9M nOpq QrSt|';",
        'recovery_token: "|1234 5678 9012 3456|"',
        # Letters and digits mixed as in no word.
        '{"password": "|xK9q mQ2vL7 p|"}',
        'if password == "|xK9q mQ2vL7|":',
    ],
)
def test_what_can_be_no_label_is_a_credential(line: str) -> None:
    before, value, after = line.split('|')
    assert secret_values([before + value + after]) == {value}


@pytest.mark.parametrize(
    'line',
    [
        '"password": "Passwords are at least 8 characters"',
        '"password": "Mindestens 8 Zeichen"',
        '"password": "2 re\u017eimo automatizavimo kodas"',
        '"password": "The KLF200 gateway asks for it"',
        '"password": "As set for SNMP v2c on the device"',
        '"api_key": "Din 32-bitars API-nyckel"',
        '"access_token": "Swing2Sleep \u5e94\u7528\u7a0b\u5e8f\u751f\u6210\u7684"',
        '"token": "6\uc790\ub9ac \uc778\uc99d \ucf54\ub4dc"',
        '"token": "Token akses tidak valid"',
        '"passcode": "Must have Some More"',
        '"passcode": "must have more"',
        '"secret": "keyboard cat"',
        'password: "plum Orbit 7 kettle"',  # It could be a label as well.
        # What stands for a value, also in a setting of the environment.
        'DB_PASSWORD="your password here"',
        'SECRET_KEY="change me please"',
        'API_KEY="Insert it here"',
        'API_TOKEN="$(cat token.txt) x"',
        'API_KEY="{{ vault }} and more"',
        'AUTH_TOKEN="Bearer <what you got>"',
        'ERROR_AUTH="Authentication went wrong"',
        'FORGOT_PASSWORD="Mot de passe oubli\u00e9"',
        'DEPLOY_KEY="ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIq7Rt2Lm9Xc4Vb8Nz5Wd3 me@door"',
        # A name that is about a secret, or of data.
        'PASSWORD_PROMPT="Say it twice"',
        'password_hint: "xK9q mQ2vL7"',
        'sort_key = "xK9q mQ2vL7"',
        'DB_PASSWORD = "words in code"',
        'connect(password="plum Orbit 7 kettle")',
    ],
)
def test_a_label_or_a_placeholder_is_none(line: str) -> None:
    assert secret_values([line]) == set()


def test_it_is_hidden_without_its_blanks_too() -> None:
    """As people type an app password. In what follows, another quote begins another value."""
    text = json.dumps({'app_password': 'plfk qzrw mtyo ebnv', 'n': 1})
    clean = redact_text(f'{text}\nlogin(plfkqzrwmtyoebnv)', ())
    assert clean == '{"app_password": "[REDACTED]", "n": 1}\nlogin([REDACTED])'
