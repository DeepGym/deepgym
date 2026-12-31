/**
 * CLI agent runs as `deepgym screen` records them (src/deepgym/screen_runner.py): on a credential
 * with no per-token price, the agent's sampling says why its cost is unknown, as
 * `cost: "unknown: <why>"`.
 */

import type { TraceDetail } from '@/lib/types';
import { detail, usage } from './traces';

/** Why a run's cost is unknown, as the host relay says it (src/deepgym/cli_host_login.py). */
export const CLAUDE_CODE_LOGIN = 'A Claude Code login is not billed per token, so the USD cost is unknown';
/** The same for a Codex model provider that signs its own calls (src/deepgym/cli_codex_login.py). */
export const CODEX_SIGNS_ITS_CALLS = 'The host Codex provider signs its calls itself: USD unknown';

interface Billing {
  /** What the run cost in USD; null when it is not known. */
  cost_usd?: number | null;
  /** Why its cost is unknown, as the screen recorded it; left out, the trace says nothing of it. */
  unpriced?: string;
}

/** A finished run of the CLI agent `agent` that used tokens, billed as `billing` says. */
export function screened(
  agent: 'claude-code' | 'claude-code-outside' | 'codex',
  { cost_usd = null, unpriced }: Billing = {},
): TraceDetail {
  const run = detail(agent, { agent });
  run.trace.provenance.agent.sampling = {
    effort: 'maximum',
    attempt: 1,
    ...(unpriced === undefined ? {} : { cost: `unknown: ${unpriced}` }),
  };
  run.trace.usage = usage({ input_tokens: 62, output_tokens: 2400, cache_read_tokens: 150000 });
  run.trace.cost_usd = cost_usd;
  return run;
}
