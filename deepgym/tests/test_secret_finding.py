"""Which values of a text are taken for credentials. Most ordinary code and words are not, so that a
recorded run reads as it was written; what may be a credential is, however much it looks like code
or words. A `|` stands before and after the value in question. Every value here is made up."""

import subprocess
import sys
from pathlib import Path

import pytest

from deepgym import redaction, secret_finding
from deepgym.secret_finding import secret_values

RECOVERY_PHRASE = 'maple-cedar-orchid-falcon-garden-sea-sun-day-oak-ivy-fig-ash'
CODE = [
    'd = |pathlib.Path(sys.argv[1])|',
    'key = |key.strip()|',
    'token = |jwt.encode(|',
    'token = |client.tokens.create(name=user.name)|',
    'exit_limiter = |CapacityLimiter(1)|',
    'self.repository_v2 = |BillingRepositoryV2(session)|',
    'address = |str(IPv4Address(hostname))|',
    'digest = |Sha256Sum([]byte(text))|',
    'auth_flow: |OAuthFlow(client_name)|',
    'password = |getpass.getpass()|',
    'password = |c->argv[1]|;',
    '     7\tpassword = |unquote(user_password)|',
    'self.password = |self.vault.read(ROW)[0]|',
    '    api_key=|settings.get_api_key()|,',
    '    pass_fds=|(fileno,)|,',
    'cache_key = |_get_cache_key(|',
    'cache_key = |lookup(table)|',
    '_KEY_NAMES = |frozenset({|',
    'key = |registry_key.format(name=name|,',
    'authkey=|process.current_process().authkey)|',
    'telemetry: |Annotated[|',
    'token_lifetime: |Optional[int]|',
    'password: |SecretStr|',
    'auth: |AuthConfig|',
    '  key: |GateKey|;',
    'this.password = |userInput|;',
    'this.password = |form.password|;',
    '    wifi_passphrase=|user_passphrase|,',
    'public_key = |nullptr|;',
    '    password=|user_input|,',
    '  token: |authToken|,',
    '  apiKey: |process.env.API_KEY!|,',
    'hasDoorKey: |!!doorKey|,',
    'hasToken: |!!house.door.token|,',
    'orchidKey = |getGarden().getPlaceOfOrchids()|',
    'orderTokenSecret = |isOpenOrGone(orderTokenSecret)|',
]
WORDS = [
    "token_type = '|content-type|'",
    'token_endpoint: |/oauth/token|',
    "token_endpoint_auth_method: '|client_secret_basic|',",
    "accessorKey: '|created_at|',",
    "accessorKey: '|createdAt|',",
    'apiKey: |process.env.API_KEY|',
    "keyboardMode: '|arrow-keys-only|',",
    'foreignKey: "|customerId|"',
    'ROOT_KEY = "|__root_validator_config__|"',
    "key: '|X-Accel-Buffering|',",
    'key: |/api/activity/unread|',
    'secret_name: |my-app-config|',
    "'max_tokens': '|token_limit|',",
    'TOKEN_URL = "|https://auth.example.org/oauth/token|"',
    'tokens_key = "|https://example.org/pages|"',
    'api_key_env = "|OPENAI_API_KEY|"',
    'pixels: |Uint8ClampedArray|;',
    "model='|Qwen/Qwen2.5-0.5B-Instruct|',",
    'self._sort_keys = |sort_keys|',
    'GoTypes: |file_acme_iam_v3_admin_operation_metadata_message_proto_goTypes|,',
    'self.aws_secret_access_key = |aws_secret_access_key|',
    'api-key: |api-key|',
    'pw: |Playwright|,',
    'pw = |pairwise|',
    '"password": "|required|",',
    'token: |incorrect|',
    '"api_key": "|[redacted]|",',
    'password: |**********|',
    "credentials: '|same-origin|',",
    'https://example.org/issues?q=|is%3Aopen+label%3A%22good+first+issue%22|',
    'DATABASE_URL=postgres://postgres:|postgres|@db:5432/app',
    'http://minioadmin:|minioadmin|@s3:9000',
    'Bearer |authentication| is used here.',
    'After each bearer |request.| Then',
    # The first word of the next line.
    'scheme: bearer\n|bearerFormat|: JWT',
    'token_type: bearer\n|expires_in|: 3600',
    'scheme: bearer\n|internationalization|: true',
    'auth = Bearer\n|response| = requests.get(url)',
    "KeyError: '|revenue_2024|'",
    'raise TokenError("|invalid_request_2|")',
    'TokenExpiredError: |orchid-lantern-77|',
    'tokenCount: |orchidsInAll|,',
    'secretName: |web-tls-01|',
    'user.passwordField.text = |password|',
    'sh -c "echo \'passphrase: |passphrase|\\n\'"',
    'jq --sort-keys |data/2024.json|',
    'sort_key = "|customer-%s|"',
]
# The same shapes, and still a credential.
CREDENTIALS = [
    'DB_PASSWORD=|open(door).now|',
    'export db_password=|open(door).now|',
    'password: |ab(c)d2024|',
    'password: |Winter(2024)|',
    'password = |welcome[1]|',
    'password: |maple(battery)|',
    'password: |lantern(maple)orchid|',
    'password = |lantern(maple](door)|',
    'token: |orchid((lantern|',
    'token = |xq7(zkvbq)|',
    'password = |kXwPzqLm(|',
    'stripe_key: |w7Kq[tR2x]|',
    'DB_PASSWORD=|ab12.cd34ef;|',
    'Password=|sunshinecake;|',
    '  password: |sunshinecake|,',
    'password = |sunshinecake|',
    'password: |MySunshine|',
    'password: |rootpassword|',
    'password: |dev-secret|',
    'password = "|golden_secret|"',
    'password: |cedar_maple_orchid_token|',
    'password: |SecretGarden|',
    'password: |SecretMonkey|',
    'auth_password: |PassTheSalt|',
    'DB_PASSWORD="|SECRET_GARDEN|"',
    'client_secret: "|SECRET_GARDEN|"',
    'client_secret: |supersecret|',
    'passwort: |SunshineValley176|',
    'contraseña: "|SunshineValley176|"',
    'password: |correct-horse-battery-staple|',
    'password: |timestamp|',
    "API_KEY = '|correct_horse_battery|'",
    "password = '|ORCHID_LANTERN_MAPLE|'",
    "password = '|LANTERN_KEY|'",
    'client_secret=|GoldenLantern|',
    'token_2 = "|sunshine-cake|"',
    '- name: DB_PASSWORD\n  value: |OrchidLantern77Maple|',
    'postgres://app:|password1|@localhost/db',
    '+postgres://app:|orchid_2024|@db/app',
    '     7\t-https://door:|orchid_2024|@example.org/doors.git',
    'doors.patch:7:+https://door:|orchid_2024|@example.org/doors.git',
    "cache_key = '|xK9mQ2vLp7RtZ8wq|'",
    'stripe_key: |sKdWxoTbqRnZ|',
    'stripe_key: |OAKUEBOlimeta|',
    'stripe_key: |tKqgJdhciRho|',
    'stripe_key: |qzvwplmnbtrd|',
    'stripe_key: |zowerkmbtula|',
    'stripe_key: |qzvwplmnbtrdxkwq|',
    'stripe_key: |qzv!wplm@nbt|',
    'dsn: |OrchidLantern48151623|',
    'dsn: |kX7q[wT2]mB9zRx4Q|',
    'cache_key: |orchid48151623|',
    'session_key_name: |prod/worker/aB3xK9mQ2vLp7RtZ|',
    'repository: |Xk29fJ2LqP0aZ8mN|',
    'wifi_key: |miGieph8|',
    'totp_key: |QMHV-CBEQ-KSUO-G3IY|',
    '"2fa_secret": "|QMHVCBEQKSUOG3IY|"',
    'AZURE_DEVOPS_PAT: |q7kz3mvn2xw8trp4lbd6|',
    'airtable_token: |patQ7kz3mVn2xW8t.0f3a9c1e7b5d2f8a|',
    f'wallet_key: |{RECOVERY_PHRASE.replace("-", ".")}|',
    'gmail_key: |pybh-nlsc-gsly-amfa|',
    'gmail_key: |zowekurmabytelin|',
    'product_key: |SULC-MBLW-SNFH-CBDE-M|',
    'device_key: |RK-SULC-MBLW-SNFH|',
    f'wallet_key: |{RECOVERY_PHRASE}|',
    'Authorization: Bearer |request-4f9a8b7c21|',
    'curl -H "Authorization: |q7kz3mvn2xw8trp4lbd6|" https://example.org',
    'Authorization:\n    "Basic |YXBwOmxhbnRlcm4tb3JjaGlk|"',
    'Authorization: Bearer\n  |q7kz3mvn2xw8trp4lbd6|',  # a terminal has put it on the next line
    'REDIS_URL=redis://:|q7kz3mvn2xw8trp4lbd6|@redis:6379/0',
    'DB_PASSWORD=|**a(b12cd|',
    'password: |(orchid[lantern(|',
    'password: |!!{orchid-lantern|',
    'token = |orchid.lantern\\|',
    'auth_01: |orchid-lantern|',
    'auth01: |orchid-lantern|',
    "curl -b 'session=|q7kz3mvn2xw8trp4lbd6|' https://example.org",
    'Cookie: user_info=|q7kz3mvn2xw8trp4lbd6|',
    '{"stripe_key":"|7f3a9b1c-11ef-4a2b-9c3d-0f1e2d3c4b5a|","n":1}',
    'cache_key: |7f3a9b1c-11ef-4a2b-9c3d-0f1e2d3c4b5a|',
    'auth_0: |orchid-lantern-77|',
    'mail_password: |your-lantern|',
    'mail_password: |yourcompass|',
    'PETCLINIC_PASSWORD=|petclinic|',
    'api_key_error: |orchid-lantern-77|',
    'run --token |orchid_2024/01/aB3xK9mQ|',
    '--disk-key |471108-151234-567890-112358|',
]


def _found(line: str) -> bool:
    before, value, after = line.split('|')
    return any(value in found for found in secret_values([before + value + after]))


@pytest.mark.parametrize('line', [*CODE, *WORDS])
def test_ordinary_code_and_words_are_no_credential(line: str) -> None:
    assert not _found(line)


@pytest.mark.parametrize('line', CREDENTIALS)
def test_what_may_be_a_credential_is_found_though_it_looks_like_code_or_words(line: str) -> None:
    assert _found(line)


@pytest.mark.parametrize(
    'line',
    [
        # A password that is itself the word or the name for a secret is a placeholder.
        'DB_PASSWORD=|password|',
        'password: "|MY_SECRET_PASSWORD|"',
        'password: |dev_secret|',
        'client_secret: |SecretKey|',
        # The published password of an image.
        'POSTGRES_PASSWORD: |postgres|',
        'MINIO_ROOT_PASSWORD=|minioadmin|',
        'ORCHID_API_KEY=|your_orchid_api_key_here|',
        'JWT_SECRET: "|your-super-secret-jwt-key|"',
        '- **Password:** `|your-password-here|`',
        # Words under a name that says nothing of a secret, or only key: keys are not made of words.
        'STRIPE_KEY: |cedar-maple-staple-orchid|',
        'dsn: |OrchidLanternMaple63|',
        # Letters of one case, up to 15, under such a name: no service is known to give out these.
        # Five consonants in a row show most that are random.
        'stripe_key: |zowekurmabyt|',
        # Without quotes, what is written like code is code, under any name.
        'password: |open(door).now|',
        'db_password=|open(door).now|',
        'password = |sunshinecake|;',
        '    password=|sunshinecake|,',
    ],
)
def test_a_value_that_could_be_a_weak_credential_stays_readable_by_decision(line: str) -> None:
    assert not _found(line)


@pytest.mark.parametrize(
    'name',
    'db_pw PW dbPw DB_PW_PROD app.pw passcode doorPasscode PASS_PHRASE pass_admin client_secret_web'
    ' clientSecretWeb secretKeyBase WEBHOOK_SECRET_V2 secrets auth_token_prod recovery_key'
    ' preSharedKey API_KEYS passwort kennwort clave contraseña mot-de-passe motDePasse miClave'
    ' parola senha wachtwoord hasło heslo passord lösenord adgangskode salasana'.split(),
)
def test_under_a_name_for_a_secret_words_are_a_credential(name: str) -> None:
    assert _found(f'{name}: |orchid-lantern|') and _found(f'{name}: |orchid-lantern-77|')


@pytest.mark.parametrize(
    'name', 'pw sort_key max_tokens token_type secret_name auth_header api_key_id'.split()
)
def test_under_a_name_that_only_has_a_word_for_one_they_are_words(name: str) -> None:
    assert not _found(f'{name}: |orchid-lantern|') and _found(f'{name}: |orchid-lantern-77|')


@pytest.mark.parametrize(
    'name',
    'pwa pwm pwa_mode gpw pwned passcodes author enclave EXCLAVE resenha mdp hasGo auth0 AUTH0_ID'
    ' KeyError'.split(),
)
def test_a_name_that_only_looks_like_one_says_nothing(name: str) -> None:
    assert not _found(f'{name}: |orchid-lantern|') and not _found(f'{name}: |orchid-lantern-77|')


@pytest.mark.parametrize('name', 'token_type_hint oauth_token_setter auth_host tokens key'.split())
def test_in_the_middle_of_a_line_the_word_for_a_secret_is_the_last_in_its_name(name: str) -> None:
    for (
        words
    ) in 'orchid-lantern orchid-lantern-77 orchid2-lantern user:42:profile 104857600'.split():
        assert not _found(f'open({name}="|{words}|")')
    assert _found(f'open({name}="|q7kz3mvn2xw8trp4lbd6|")')


@pytest.mark.parametrize(
    'name', 'token AuthToken_2 SecretString secret_value db_password_prod'.split()
)
def test_there_too_words_are_a_credential_under_a_name_for_one(name: str) -> None:
    assert secret_values([f'open({name}="orchid-lantern")'])


@pytest.mark.parametrize('name', ['AZURE_STORAGE_KEY', 'samlTestPrimaryKey', 'COOKIE_HASH_KEY'])
@pytest.mark.parametrize(
    'form',
    [
        'environment:\n  - {}=|{}|',
        '+{}=|{}|',
        'docker run -e {}=|{}| app',
        'const {} = "|{}|";',
        '.env:7:{}=|{}|',
    ],
)
def test_under_a_key_of_data_only_an_id_is_none(name: str, form: str) -> None:
    for strong in (
        'Xk9mQ2vLp7RtZ8wqB4nTs6Yc1==',
        'MIIEowIBAAKCAQEAq7kz3mvn2xw8trp4',
        '9f2c4e7a1b3d5f60',
    ):
        assert _found(form.format(name, strong))
    assert not _found(form.format(name, 'user:7f3a9b1c-11ef-4a2b-9c3d-0f1e2d3c4b5a'))


def test_a_private_key_ends_at_the_first_end_after_it() -> None:
    begin, end = '-----BEGIN RSA PRIVATE KEY-----', '-----END RSA PRIVATE KEY-----'
    cut, whole = 'MIIEowIBAAKCAQEAorchid\nlantern', 'MIIEowIBAAKCAQEAmaple\ncedar'
    text = f'$ head -3 old.pem\n{begin}\n{cut}\n$ cat new.pem\n{begin}\n{whole}\n{end}\n$ ls'
    (found,) = secret_values([text])
    assert found.startswith(f'{begin}\n{cut}') and found.endswith(f'{whole}\n{end}')
    assert secret_values([text.replace(end, '')]) == set()


LONG_LINES = """
import resource
from deepgym.secret_finding import secret_values
from tests.linear_time import assert_linear_time
resource.setrlimit(resource.RLIMIT_CPU, (300, 300))  # a text that is never read ends here

def texts(many):
    brackets = 'f' + '(' * many + ')' * many
    for value in ('a' * many, 'ab-' * many, 'KeyAuth' * many, brackets, 'alt+' * many):
        yield [f'cache_key: {value}!', f'token = {value}', f'auth: {value}', f'x: A1{value}']
    for name in ('token_' * many, 'KeyAuth' * many, 'cursor_' * many):
        yield [f'{name}type: orchidlantern']
    yield ['eyJaaaaaaaaaaaa-' * many, 'eyJaaaaaaaaaaaa' * many, '\u00f1eyJaaaaaaaaaaaa' * many]
    yield ['eyJaaaaaaaaaaaa.' * many, 'eyJaaaaaaaaaaaa.' + '-eyJaaaaaaaaaaaa' * many]
    yield ['figd_-' * many, 'hvs.-' * many]
    keys = ('aB3' * 13 + 'c ') * (many // 10)
    yield ['x' * many, 'aB3+' * many, keys.replace(' ', '.'), keys, keys + 'aws']
    yield ['-----BEGIN PRIVATE KEY-----\\n' * many]
    yield ['token: ' + '\\\\' * many + '!', 'token: ' + '\\\\n' * many + '!', 'bearer ' * many]
    yield ['token: your' + 'key' * many + '!', 'token: your' + '-key' * many + '!']
    yield ['authorization: ' + 'a' * many, 'bearer' + '\\n' * many, 'a://' * many]
    yield ['a-' * many + '://', '-+' * many + 'a://', 'bearer\\n' * many]

for short, long in zip(texts(2_500), texts(40_000)):
    assert_linear_time(secret_values, short, long)
print('read')
"""


def test_a_long_line_is_read_at_once() -> None:
    # A pattern that can split a run of letters in many ways would try them all, and never end.
    command, here = [sys.executable, '-c', LONG_LINES], Path(__file__).parents[1]
    run = subprocess.run(command, capture_output=True, text=True, cwd=here)
    assert run.stdout == 'read\n', run.stderr


def test_it_is_still_imported_from_where_it_was() -> None:
    assert redaction.secret_values is secret_finding.secret_values
