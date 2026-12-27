"""A credential that is known by its shape is found without a name. All here are made up."""

from base64 import urlsafe_b64encode

import pytest

from deepgym.secret_finding import secret_values
from tests.made_up_credentials import KINDS, values

KEY, *KEYS = values('AWS secret', KINDS['AWS secret'], 2000)
(KEY_ID,) = values('AWS key id', KINDS['AWS key id'], 1)


def test_an_aws_secret_is_known_by_its_length_and_its_signs() -> None:
    missed = [key for key in KEYS if secret_values([f'AWS says {key} is wrong']) != {key}]
    assert len(missed) < 2  # One in 8,000 reads like a long name.
    assert secret_values([f'{KEY} and {KEYS[0]} are wrong, says AWS']) == {KEY, KEYS[0]}


@pytest.mark.parametrize('form', ['{}', 'x={}', '["{}"]', 'It is {}.', 'é {}\n', '{},7', '7:{}'])
def test_it_can_stand_beside_much(form: str) -> None:
    assert KEY in secret_values([f'~/.aws/credentials has\n{form.format(KEY)}'])


@pytest.mark.parametrize(
    'hint', ['AWS', 'aws_region', 'awsKeys', 'Amazon', 'import boto3', 's3://orchids', KEY_ID]
)
def test_it_is_one_only_in_a_text_about_aws(hint: str) -> None:
    """Thirty letters in base64 look the same, and what a run says has to stay readable."""
    assert KEY in secret_values([f'{KEY}\nand far below {hint}'])
    assert secret_values([f'{KEY}\nand far below it draws jaws, class3 and s3x']) == set()


@pytest.mark.parametrize(
    'text',
    [
        '3a5f086e950453e56389d8c5f673b007f7900e96',  # a commit, and a thumbprint
        '3A5F086E950453E56389D8C5F673B007F7900E96',
        'V1OrchidGardenExternalKeysPostRequestAws',
        'Users/Shared/Data2024/Projects/Orchid/v1',
        *(KEY[1:], f'{KEY}7'),  # 39 and 41 of the signs
        *(f'sha1_{KEY}', f'{KEY}-lantern', f'{KEY}_7', f'{KEY}.png', f'{KEY}=='),  # parts of more
    ],
)
def test_what_is_nearly_so_long_or_made_of_words_is_none(text: str) -> None:
    assert secret_values([f'see {text} in AWS']) == set()


@pytest.mark.parametrize(
    'parts',
    [
        ('{"alg":"HS256"}', '{"id":7}', 'a signature of 32 bytes, made up'),
        ('{"alg":"HS256"}', '{\n  "sub": "app"\n}', 'a signature of 32 bytes, made up'),
        ('{"alg":"dir","enc":"A256GCM"}', '', 'twelve bytes', 'what is in it', 'sixteen of a tag'),
        ('{"alg":"RSA-OAEP"}', 'its key', 'twelve bytes', 'what is in it', 'sixteen of a tag'),
    ],
    ids=['short', 'indented', 'encrypted', 'encrypted with a key'],
)
def test_a_jwt_is_found_whole(parts: tuple[str, ...]) -> None:
    encoded = [urlsafe_b64encode(part.encode()).decode().rstrip('=') for part in parts]
    token = '.'.join(encoded)
    assert secret_values([f'the token {token} has expired']) == {token}
    assert secret_values(['.'.join(encoded[:2])]) == set()  # Without the rest it opens nothing.
