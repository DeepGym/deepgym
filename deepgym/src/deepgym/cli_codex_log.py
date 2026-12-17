"""The model Codex says answered each call, from its own log.

Codex's ``--json`` events name no model unless the provider served another than the one
requested (a reroute, see :mod:`deepgym.agents.cli_events`). It does read the
provider's ``openai-model`` response header on every call, and when that names the
requested model it logs one line at info level, which ``CODEX_LOG`` turns on.
"""

from __future__ import annotations

import re

# RUST_LOG for the Codex CLI, which replaces its default for `codex exec`
# (EXEC_DEFAULT_LOG_FILTER, codex-rs/exec/src/lib.rs at rust-v0.177.4), so that default
# comes first. The session target adds the served-model line.
CODEX_LOG = (
    'error,codex_mcp_startup=warn,opentelemetry_sdk=off,opentelemetry_otlp=off,'
    'codex_core::session=info'
)
# The line maybe_warn_on_server_model_mismatch logs (codex-rs/core/src/session/mod.rs at
# rust-v0.177.4), after the timestamp, level and any span names tracing prints.
_SERVED = re.compile(
    r'^\d{4}-\d\d-\d\dT[\d:.]+Z +INFO (?:\S.*: )?codex_core::session: '
    r'server reported model (?P<model>\S+) \(matches requested model\)$',
    re.MULTILINE,
)


def served_by_codex(output: str, requested: str) -> list[str]:
    """Return the model Codex logged for each call in *output* that *requested* answered.

    Codex logs the line only when the header names the requested model, compared as Codex
    compares them, case aside. A line that names another model is not taken.
    """
    wanted = requested.lower()
    return [
        found['model'] for found in _SERVED.finditer(output) if found['model'].lower() == wanted
    ]
