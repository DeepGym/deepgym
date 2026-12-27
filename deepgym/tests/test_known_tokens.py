"""A token of each known kind is found by its form alone, in a text that does not say what it is.
All here are made up: random characters behind the letters that a kind begins with."""

import base64
import random
from pathlib import Path

import pytest

from deepgym.known_tokens import FORMS
from deepgym.redaction import redact_text
from deepgym.secret_finding import secret_values
from tests.made_up_credentials import (
    BASE32,
    BASE64,
    CAPITALS,
    DIGITS,
    HEX,
    PLAIN,
    URL_SAFE,
    Make,
    joined,
    of,
    values,
)

_AGE = '023456789ACDEFGHJKLMNPQRSTUVWXYZ'


def _bot(rng: random.Random) -> str:
    """The number of a bot in base64, as Discord begins its token."""
    return base64.b64encode(str(rng.randrange(10**17, 10**18)).encode()).decode()


def _jwt(rng: random.Random) -> str:
    parts = (b'{"alg":"HS256"}', b'{"id":7}', rng.randbytes(32))
    return '.'.join(base64.urlsafe_b64encode(part).decode().rstrip('=') for part in parts)


TOKENS: dict[str, tuple[Make, ...]] = {
    'OpenAI, Anthropic': (of(URL_SAFE, 20, 'sk-'), of(URL_SAFE, 99, 'sk-ant-api03-')),
    'Groq': (of(PLAIN, 52, 'gsk_'),),
    'xAI': (of(PLAIN, 80, 'xai-'),),
    'Perplexity': (of(PLAIN, 48, 'pplx-'),),
    'Replicate': (of(PLAIN, 37, 'r8_'),),
    'NVIDIA': (of(URL_SAFE, 64, 'nvapi-'),),
    'LangSmith': (joined('lsv2_pt_', of(HEX, 32), '_', of(HEX, 10)),),
    'ElevenLabs': (of(HEX, 48, 'sk_'),),
    'Hugging Face': (of(PLAIN, 34, 'hf_'), of(PLAIN, 34, 'api_org_')),
    'GitHub': (of(PLAIN, 36, 'ghp_'), of(PLAIN, 36, 'ghs_'), of(PLAIN, 82, 'github_pat_')),
    'GitLab': (of(URL_SAFE, 20, 'glpat-'), of(URL_SAFE, 20, 'glrt-'), of(HEX, 40, 'glptt-')),
    'npm': (of(PLAIN, 36, 'npm_'),),
    'PyPI': (of(URL_SAFE, 50, 'pypi-AgEIcHlwaS5vcmc'),),
    'RubyGems': (of(HEX, 48, 'rubygems_'),),
    'Docker': (of(URL_SAFE, 27, 'dckr_pat_'), of(URL_SAFE, 32, 'dckr_oat_')),
    'AWS': (of(BASE32, 16, 'AKIA'), of(BASE32, 16, 'ASIA'), of(BASE64, 109, 'ABSK')),
    'Google': (
        of(URL_SAFE, 35, 'AIza'),
        of(URL_SAFE, 28, 'GOCSPX-'),
        of(URL_SAFE, 160, 'ya29.'),
    ),
    'Azure': (of(PLAIN + '_-~', 34, 'abc8Q~'),),
    'Alibaba': (of(PLAIN, 20, 'LTAI'),),
    'Cloudflare': (
        joined('cfut_', of(PLAIN, 40), of(HEX, 8)),
        of(URL_SAFE, 40, 'cfoat_'),
        joined('v1.0-', of(HEX, 24), '-', of(HEX, 146)),
    ),
    'DigitalOcean': (of(HEX, 64, 'dop_v1_'), of(HEX, 64, 'doo_v1_')),
    'Heroku': (of(URL_SAFE, 58, 'HRKU-AA'),),
    'Fly': (of(URL_SAFE, 43, 'fo1_'), of(BASE64, 100, 'fm2_')),
    'Databricks': (of(HEX, 32, 'dapi'),),
    'Supabase': (
        of(HEX, 40, 'sbp_'),
        joined('sb_secret_', of(URL_SAFE, 22), '_', of(PLAIN, 8)),
    ),
    'PlanetScale': (of(URL_SAFE, 32, 'pscale_tkn_'), of(URL_SAFE, 32, 'pscale_pw_')),
    'Vault': (of(PLAIN, 24, 'hvs.'), of(PLAIN, 24, 'hvr.'), of(URL_SAFE, 138, 'hvb.')),
    'Terraform': (joined(of(PLAIN, 14), '.atlasv1.', of(URL_SAFE, 60)),),
    'Pulumi': (of(HEX, 40, 'pul-'),),
    'Doppler': (of(PLAIN, 40, 'dp.pt.'), of(PLAIN, 43, 'dp.said.'), of(PLAIN, 43, 'dp.st.prd_eu.')),
    'OpenShift': (of(URL_SAFE, 43, 'sha256~'),),
    'Tailscale': (joined('tskey-auth-', of(PLAIN, 17), '-', of(PLAIN, 32)),),
    '1Password': (of(BASE64, 250, 'ops_eyJ'),),
    'age': (of(_AGE, 58, 'AGE-SECRET-KEY-1'),),
    'E2B, Daytona, Modal': (
        of(HEX, 40, 'e2b_'),
        of(HEX, 64, 'dtn_'),
        of(PLAIN, 22, 'ak-'),
        of(PLAIN, 22, 'as-'),
    ),
    'Stripe': (
        of(PLAIN, 24, 'sk_live_'),
        of(PLAIN, 24, 'sk_test_'),
        of(PLAIN, 24, 'rk_test_'),
        of(BASE64, 32, 'whsec_'),
    ),
    'Shopify': (of(HEX, 32, 'shpat_'), of(HEX, 32, 'shpss_')),
    'Square': (of(URL_SAFE, 22, 'sq0atp-'), of(URL_SAFE, 43, 'sq0csp-')),
    'Slack': (
        joined('xoxb-', of(DIGITS, 12), '-', of(PLAIN, 24)),
        of(PLAIN, 10, 'xoxp-'),
        joined('xapp-1-', of(CAPITALS, 11, 'A'), '-', of(DIGITS, 13), '-', of(HEX, 64)),
    ),
    'Telegram': (joined(of(DIGITS, 10), ':AA', of(URL_SAFE, 33)),),
    'Discord': (joined(_bot, '.', of(URL_SAFE, 6), '.', of(URL_SAFE, 27)),),
    'SendGrid': (joined('SG.', of(URL_SAFE, 22), '.', of(URL_SAFE, 43)),),
    'Mailchimp': (of(HEX, 32, after='-us14'),),
    'Brevo': (joined('xkeysib-', of(HEX, 64), '-', of(PLAIN, 16)),),
    'Notion': (joined('ntn_', of(DIGITS, 11), of(PLAIN, 35)),),
    'Linear': (of(PLAIN, 40, 'lin_api_'),),
    'Airtable': (joined('pat', of(PLAIN, 14), '.', of(HEX, 64)),),
    'Figma': (of(URL_SAFE, 40, 'figd_'),),
    'Postman': (joined('PMAK-', of(HEX, 24), '-', of(HEX, 34)),),
    'Atlassian': (of(URL_SAFE, 99, 'ATATT3xFfG'), of(URL_SAFE, 99, 'ATCTT3xFfG')),
    'Grafana': (joined('glsa_', of(PLAIN, 32), '_', of(HEX, 8)), of(BASE64, 40, 'glc_')),
    'Sentry': (
        joined('sntrys_eyJ', of(BASE64, 60), '_', of(BASE64, 43)),
        of(HEX, 64, 'sntryu_'),
    ),
    'JWT': (_jwt,),
}
_EACH = [(kind, make) for kind, makes in TOKENS.items() for make in makes]


def test_each_kind_is_tried_here_and_stands_in_the_guide() -> None:
    assert TOKENS.keys() == FORMS.keys()
    guide = (Path(__file__).parents[1] / 'docs' / 'traces.md').read_text(encoding='utf-8')
    assert [name for kind in FORMS for name in kind.split(', ') if name not in guide] == []


@pytest.mark.parametrize(('kind', 'make'), _EACH, ids=[kind for kind, _ in _EACH])
def test_a_token_is_found_whole_wherever_it_stands(kind: str, make: Make) -> None:
    for token in values(kind, make, 20):
        assert secret_values([f'It answered {token} and more']) == {token}
        assert secret_values([f'\u9375\u306f{token}\u3067\u3059']) == {token}  # "The key is ..."
        for text in (token, f'["{token}",7]', f'é {token}\n', f'x={token}&y=1', f'({token})'):
            assert token not in redact_text(text, ())


@pytest.mark.parametrize('kind', sorted(FORMS.keys() - {'Slack', 'Tailscale'}))
def test_half_of_one_is_none(kind: str) -> None:
    """A short run behind the same letters can be a word. Those two can be short themselves."""
    (token,) = values(kind, TOKENS[kind][0], 1)
    assert secret_values([f'It answered {token[: len(token) // 2]} and more']) == set()


@pytest.mark.parametrize(
    'text',
    [
        'sha256-RFWPLDbv2BY+rCkDzsE+0fr8ylGr2R2faWMGklR/QhA=',  # as a lockfile has them
        'the task sk_buff_head_init_and_queue_purge_all of the kernel',
        'a desk-with-a-lamp-and-a-chair-in-it and disk_test_0f1e2d3c4b5a69788796',
        'figure_captions_for_the_second_chapter_of_the_report',
        'patchwork.0f1e2d3c4b5a69788796a5b4c3d2e1f0',
        'pulsar-0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c',
        '3a5f086e950453e56389d8c5f673b007f7900e96-us-east-1',
        '2026-12-27T10:15:00.123456789Z:AAAA',
        'MessageDispatcherFactory.native.createDefaultInstanceForWindow',
        # The names of functions, as those of code are.
        'r8_unet_block_out_channels_and_attention_heads',
        'figo_get_wide_field_aperture_and_exposure_time_table',
        'sb_secret_from_the_environment_or_none(name)',
        'hvs.read_the_secret_version_of(path)',
    ],
)
def test_what_begins_nearly_so_is_none(text: str) -> None:
    assert secret_values([f'It answered {text} and more']) == set()
