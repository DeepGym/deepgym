"""Made-up credentials: of the common kinds, and in the shapes that well-known services give out
with the names those go by. They are random with a fixed seed. None was ever a credential."""

import base64
import random
import string
from collections.abc import Callable, Iterator

SEED = 20261225
SMALL, CAPITALS, DIGITS = string.ascii_lowercase, string.ascii_uppercase, string.digits
LETTERS = SMALL + CAPITALS
PLAIN = LETTERS + DIGITS
HEX, BASE32, URL_SAFE, BASE64 = DIGITS + 'abcdef', CAPITALS + '234567', PLAIN + '_-', PLAIN + '+/'
SIGNS = '!#&()*+,-:;=?@[]^_|~'
WORDS = 'anchor battery cedar copper falcon garden harbor lantern maple orchid purple'.split()

Make = Callable[[random.Random], str]


def of(alphabet: str, length: int, before: str = '', after: str = '') -> Make:
    return lambda rng: before + ''.join(rng.choices(alphabet, k=length)) + after


def groups(alphabet: str, size: int, count: int) -> Make:
    return lambda rng: '-'.join(of(alphabet, size)(rng) for _ in range(count))


def joined(*parts: str | Make) -> Make:
    return lambda rng: ''.join(part if isinstance(part, str) else part(rng) for part in parts)


def base64_of(size: int) -> Make:
    return lambda rng: base64.b64encode(rng.randbytes(size)).decode()


def uuid(rng: random.Random) -> str:
    return '-'.join(rng.randbytes(size).hex() for size in (4, 2, 2, 2, 6))


def password(alphabet: str, length: int) -> Make:
    """A letter, then one of each sort and the rest from *alphabet*, as generators make them."""

    def make(rng: random.Random) -> str:
        signs = [char for char in alphabet if not char.isalnum()]
        some = [rng.choice(sort) for sort in (SMALL, CAPITALS, DIGITS, signs) if sort]
        some += rng.choices(alphabet, k=length - len(some) - 1)
        rng.shuffle(some)
        return rng.choice(LETTERS) + ''.join(some)

    return make


def pronounceable(length: int) -> Make:
    """Vowels and consonants by turns, with one capital and one digit, as pwgen makes them."""

    def make(rng: random.Random) -> str:
        sounds = ('a e i o u ae ei oo'.split(), 'b ch d f g h k l m n ph r s sh t th v z'.split())
        chars = list(''.join(rng.choice(sounds[at % 2]) for at in range(length))[:length])
        capital, digit = rng.sample(range(length), 2)
        chars[capital], chars[digit] = chars[capital].upper(), rng.choice(DIGITS)
        return ''.join(chars)

    return make


def phrase(count: int, join: str, *, title: bool = False, digits: int = 0) -> Make:
    def make(rng: random.Random) -> str:
        words = rng.sample(WORDS, count)
        phrase = join.join(word.title() if title else word for word in words)
        return phrase + of(DIGITS, digits)(rng)

    return make


KINDS: dict[str, Make] = {
    'AWS key id': of(BASE32, 16, 'AKIA'),
    'AWS secret': of(BASE64, 40),
    'Google API key': of(URL_SAFE, 35, 'AIza'),
    'Azure client secret': of(PLAIN + '_-~', 34, 'abc8Q~'),
    'GitHub token': of(PLAIN, 36, 'ghp_'),
    'Stripe key': of(PLAIN, 24, 'sk_live_'),
    'webhook secret': of(PLAIN, 32, 'whsec_'),
    'base64 key': base64_of(32),
    'base64url key': lambda rng: base64.urlsafe_b64encode(rng.randbytes(32)).decode().rstrip('='),
    'hex key of 32': of(HEX, 32),
    'hex key of 64': of(HEX, 64),
    'UUID': uuid,
    'letters and digits': of(PLAIN, 20),
    'letters': of(LETTERS, 24),
    'small letters': of(SMALL, 16),
    'password of 12': password(PLAIN, 12),
    'password of 24': password(PLAIN, 24),
    'password of 12 with signs': password(PLAIN + SIGNS, 12),
    'password of 24 with signs': password(PLAIN + SIGNS, 24),
    'password with brackets': joined(of(SMALL, 2), '(k)x7q2'),
    'passphrase with -': phrase(4, '-'),
    'passphrase with _': phrase(4, '_'),
    'passphrase in one': phrase(3, ''),
    'passphrase in capitals': phrase(3, '', title=True),
    'words and a number': phrase(2, '', title=True, digits=2),
    'word in brackets': lambda rng: '{}({})'.format(*rng.sample(WORDS, 2)),
}
NAMES = (
    'DB_PASSWORD password spring.datasource.password db_password_prod db_pw passcode API_KEY apiKey'
    ' X-Api-Key client_secret AUTH_TOKEN'
).split()
# What a service gives out, and the names it goes by there or in the settings of its users.
SERVICES: dict[str, tuple[Make, str]] = {
    'AWS secret access key': (of(BASE64, 40), 'aws secret access key, s3 key'),
    'Apple app password': (groups(SMALL, 4, 4), 'apple app specific password, altool key'),
    'Google app password': (groups(SMALL, 4, 4), 'gmail app password, gmail key'),
    'Google client secret': (of(URL_SAFE, 28, 'GOCSPX-'), 'google client secret'),
    'Fastmail app password': (groups(SMALL + '234567', 4, 4), 'fastmail password, jmap key'),
    'Azure storage key': (base64_of(64), 'azure storage account key, primary key'),
    'Azure signature': (joined('sv=2022-11-02&sig=', of(PLAIN, 42), '%3D'), 'sas token, sas key'),
    'Azure DevOps token': (of(SMALL + '234567', 52), 'devops key'),
    'Heroku key': (uuid, 'heroku api key, heroku key'),
    'Cloudflare token': (of(URL_SAFE, 40), 'cloudflare api token, cf key'),
    'Slack webhook': (joined(of(PLAIN, 9, 'T'), '/', of(PLAIN, 24, 'B')), 'slack webhook key'),
    'Telegram token': (joined(of(DIGITS, 10), ':AA', of(URL_SAFE, 33)), 'bot token, telegram key'),
    'Twilio auth token': (of(HEX, 32), 'twilio auth token, twilio key'),
    'Mailchimp key': (of(HEX, 32, after='-us14'), 'mailchimp api key, mailchimp key'),
    'Grafana token': (joined('glsa_', of(PLAIN, 32), '_', of(HEX, 8)), 'grafana key'),
    'Firebase key': (joined(of(PLAIN, 11), ':APA91b', of(URL_SAFE, 134)), 'fcm server key'),
    'LinkedIn secret': (of(PLAIN, 16), 'linkedin client secret, linkedin key'),
    'Asana token': (
        joined('1/', of(DIGITS, 16), ':', of(HEX, 32)),
        'asana access token, asana key',
    ),
    'Docker swarm token': (of(SMALL + DIGITS, 76, 'SWMTKN-1-'), 'swarm token, swarm key'),
    'one-time secret': (of(BASE32, 32), 'totp secret, mfa key'),
    'one-time secret in fours': (groups(BASE32, 4, 4), 'totp key, mfa key, google otp key'),
    'the same in small letters': (groups(SMALL + '234567', 4, 8), 'totp key, otp key'),
    'recovery code': (groups(SMALL + DIGITS, 5, 2), 'recovery key, github recovery token'),
    'recovery code of letters': (groups(SMALL, 5, 2), 'recovery key, backup key'),
    'recovery key of capitals': (groups(CAPITALS, 4, 6), 'filevault recovery key, disk key'),
    'BitLocker key': (groups(DIGITS, 6, 8), 'bitlocker recovery key, disk key'),
    'licence key': (groups(CAPITALS + DIGITS, 5, 5), 'license key, product key'),
    'licence key of letters': (groups(CAPITALS, 4, 4), 'license key, serial key'),
    'key in threes': (groups(SMALL, 3, 5), 'pairing key, door key'),
    'key in fours': (groups(PLAIN, 4, 4), 'pairing key, door key'),
    'Postgres password': (of(PLAIN, 12, 'npg_'), 'pgpassword, neon key'),
    'Elastic key': (joined(of(URL_SAFE, 20), ':', of(URL_SAFE, 22)), 'elastic api key, es key'),
    'Django key': (of(SMALL + DIGITS + '!@#$%^&*(-_=+)', 50, 'django-insecure-'), 'secret key'),
    'Laravel key': (joined('base64:', base64_of(32)), 'app key, laravel key'),
    'WordPress salt': (of(PLAIN + SIGNS + '%{}<>/.$', 63, 'w'), 'secure auth key, nonce key'),
    'WireGuard key': (base64_of(32), 'private key, preshared key, wg key'),
    'line of an SSH key': (of(BASE64, 70), 'ssh private key, deploy key, host key'),
    'Ethereum key': (of(HEX, 64, '0x'), 'deployer private key, wallet key'),
    'Wi-Fi password of 8': (pronounceable(8), 'wpa passphrase, wifi key, guest key'),
    'Wi-Fi password of 16': (pronounceable(16), 'wpa passphrase, wifi key, guest key'),
}
FORMS = {
    '.env': '{n}={v}',
    '.env, quoted': '{n}="{v}"',
    'export': "export {n}={v}\nexport HOST='db'",
    'the output of env': 'HOME=/root\n{n}={v}\nSHLVL=1',
    'the output of cat -n': '     1\tHOST=db\n     2\t{n}={v}',
    'a file an agent read': '     1\u2192host: db\n     2\u2192{n}: {v}',
    'YAML': 'db:\n    {n}: {v}\n    port: 5432',
    'YAML, quoted': "{n}: '{v}'",
    'compose': '    environment:\n      {n}: {v}',
    'TOML': '[app]\n{n} = "{v}"',
    'INI': '[client]\nuser = app\n{n} = {v}',
    'INI, tight': '[client]\nuser=app\n{n}={v}',
    'JSON': '{{\n  "user": "app",\n  "{n}": "{v}"\n}}',
    'JSON, more after it': '{{\n  "{n}": "{v}",\n  "port": 5432\n}}',
    'Python': "{n} = '{v}'",
    'Python argument': "client = Client(\n    {n}='{v}',\n)",
    'Python dict': "config = {{\n    '{n}': '{v}',\n}}",
    'JavaScript': "const config = {{\n  {n}: '{v}',\n}};",
    'header': '{n}: {v}',
}


def values(kind: str, make: Make, count: int) -> Iterator[str]:
    rng = random.Random(f'{SEED} {kind}')
    return (make(rng) for _ in range(count))


def styles(names: str) -> Iterator[str]:
    """Each of *names* as settings and code write it: API_KEY, api_key, api-key, ApiKey, apiKey."""
    for name in names.split(', '):
        snake, pascal = name.replace(' ', '_'), name.title().replace(' ', '')
        yield from (snake.upper(), snake, name.replace(' ', '-'), pascal)
        yield pascal[0].lower() + pascal[1:]
