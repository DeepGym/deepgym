"""The tokens that are known by their form alone, whatever stands beside them: letters that nothing
else begins with, or ends with, and at least so many characters after them. The forms come from the
services and from public scanners for secrets."""

from __future__ import annotations

import re

_HEX = '[0-9a-f]'
# For a token that begins as the name of a function can, `r8_unet_block_...`: it has a capital.
_CAPITAL = r'(?=[\w-]{0,36}[A-Z])'
FORMS: dict[str, str] = {
    'OpenAI, Anthropic': r'sk-[A-Za-z0-9_-]{20,}',
    'Groq': r'gsk_[A-Za-z0-9]{52,}',
    'xAI': r'xai-\w{80,}',
    'Perplexity': r'pplx-[A-Za-z0-9]{48,}',
    'Replicate': rf'r8_{_CAPITAL}[\w-]{{37,}}',
    'NVIDIA': r'nvapi-[\w-]{64,}',
    'LangSmith': rf'lsv2_(?:pt|sk)_{_HEX}{{32}}_{_HEX}{{10,}}',
    'ElevenLabs': rf'sk_{_HEX}{{48,}}',
    'Hugging Face': r'(?:hf|api_org)_[A-Za-z0-9]{20,}',
    'GitHub': r'gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{30,}',
    'GitLab': r'gl(?:pat|dt|ft|rt|ptt|cbt|soat)-[\w-]{20,}',
    'npm': r'npm_[A-Za-z0-9]{20,}',
    'PyPI': r'pypi-AgE(?:IcHlwaS5vcmc|NdGVzdC5weXBpLm9yZw)[\w-]{50,}',
    'RubyGems': rf'rubygems_{_HEX}{{48,}}',
    'Docker': r'dckr_[op]at_[\w-]{27,}',
    'AWS': r'(?:AKIA|ASIA)[0-9A-Z]{16}|ABSK[A-Za-z0-9+/]{109,}',
    'Google': r'AIza[\w-]{35,}|GOCSPX-[\w-]{20,}|ya29\.[\w-]{20,}',
    'Azure': r'[\w~.]{3}[0-9]Q~[\w~.-]{31,}',
    'Alibaba': r'LTAI[A-Za-z0-9]{20}(?![A-Za-z0-9])',
    'Cloudflare': r'cf(?:k|ut|at|ast)_[A-Za-z0-9]{40,}|cfoat_[\w.-]{40,}'
    rf'|v1\.0-{_HEX}{{24}}-{_HEX}{{146,}}',
    'DigitalOcean': rf'do[opr]_v1_{_HEX}{{64,}}',
    'Heroku': r'HRKU-AA[\w-]{58,}',
    'Fly': r'fo1_[\w-]{43,}|fm[12][ar]?_[A-Za-z0-9+/]{100,}',
    'Databricks': rf'dapi{_HEX}{{32}}(?![A-Za-z0-9])',
    'Supabase': rf'sbp_[a-z0-9]{{40,}}|sb_secret_{_CAPITAL}[\w-]{{20,}}',
    'PlanetScale': r'pscale_(?:oauth|pw|tkn)_[\w=.-]{32,}',
    'Vault': rf'hv[brs]\.{_CAPITAL}[\w-]{{24,}}',
    'Terraform': r'[A-Za-z0-9]{14}\.atlasv1\.[\w=-]{60,}',
    'Pulumi': rf'pul-{_HEX}{{40,}}',
    'Doppler': r'dp\.(?:audit|ct|pt|sa|said|scim|st(?:\.[a-z0-9_-]{2,35})?)\.[A-Za-z0-9]{40,}',
    'OpenShift': r'sha256~[\w-]{43,}',
    'Tailscale': r'tskey-[a-z]+-\w+-\w+',
    '1Password': r'ops_eyJ[A-Za-z0-9+/]{250,}',
    'age': r'AGE-SECRET-KEY-1[02-9AC-HJ-NP-Z]{58,}',
    'E2B, Daytona, Modal': r'(?:e2b|dtn)_[A-Za-z0-9]{20,}|a[ks]-[A-Za-z0-9]{22}(?![A-Za-z0-9])',
    'Stripe': r'[rs]k_(?:live|prod|test)_[A-Za-z0-9]{20,}|whsec_[A-Za-z0-9+/]{32,}',
    'Shopify': r'shp(?:at|ca|pa|ss)_[0-9a-fA-F]{32,}',
    'Square': r'sq0(?:atp|csp)-[\w-]{22,}',
    'Slack': r'xox[abeoprs]-[A-Za-z0-9-]{10,}|xapp-[0-9]-[A-Z0-9]+-[0-9]+-[a-z0-9]+',
    'Telegram': r'[0-9]{8,10}:AA[\w-]{33,}',
    # Its first part is the number of the bot, in base64.
    'Discord': r'(?:[MNO][DTjz][AEIMQUYcgk][w-z0-5]){5}[\w-]{3,8}\.[\w-]{6}\.[\w-]{27,}',
    'SendGrid': r'SG\.[\w-]{22}\.[\w-]{43,}',
    'Mailchimp': rf'{_HEX}{{32}}-us[0-9]{{1,2}}(?![A-Za-z0-9])',
    'Brevo': rf'xkeysib-{_HEX}{{64}}-[A-Za-z0-9]{{16,}}',
    'Notion': r'ntn_[0-9]{11}[A-Za-z0-9]{35,}',
    'Linear': r'lin_api_[A-Za-z0-9]{40,}',
    'Airtable': rf'pat[A-Za-z0-9]{{14}}\.{_HEX}{{64,}}',
    'Figma': rf'fig[dopu][hr]?_{_CAPITAL}[\w-]{{40,}}',
    'Postman': rf'PMAK-{_HEX}{{24}}-{_HEX}{{34,}}',
    'Atlassian': r'AT[AC]TT3xFfG[\w=+/-]{60,}',
    'Grafana': rf'glsa_[A-Za-z0-9]{{32}}_{_HEX}{{8,}}|glc_[A-Za-z0-9+/]{{32,}}',
    'Sentry': rf'sntrys_eyJ[A-Za-z0-9+/=]{{60,}}_[A-Za-z0-9+/]{{43,}}|sntryu_{_HEX}{{64,}}',
    # An encrypted one has five parts, and its second can be empty.
    'JWT': r'eyJ(?:(?![^A-Za-z0-9]eyJ)[\w-]){10,}\.[\w-]*\.[\w-]{10,}(?:\.[\w-]+){0,2}',
}
# The shortest has 15 characters. Nearly no word has, and that is seen before any form is tried. All
# are in ASCII, so a token ends where a text in Japanese goes on without a blank.
KNOWN_TOKEN = re.compile(
    rf'(?<![A-Za-z0-9])(?=[\w.:~/+-]{{15}})(?:{"|".join(FORMS.values())})', re.ASCII
)
