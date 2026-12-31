/** How a run's model calls were billed, as its trace records it. */

import type { Trace } from './types';

/**
 * How `deepgym screen` records a run whose credential has no per-token price: `cost` in the agent's
 * sampling reads `unknown: ` and then why (src/deepgym/screen_runner.py).
 */
const UNPRICED = 'unknown: ';

/**
 * The login behind such a run, by the agent that ran it. Claude Code has no per-token price only on
 * the host's login. Codex is not here: DeepGym refuses its ChatGPT login for a run, so an unpriced
 * Codex run used a model provider that signs its own calls, and that is no login.
 */
const LOGINS = new Map([
  ['claude-code', 'Claude Code login'],
  ['claude-code-outside', 'Claude Code login'],
]);

/**
 * The login that a run's model calls went through, such as "Claude Code login"; null for a run
 * billed per token, and for one whose trace does not say.
 */
export function usedLogin({ provenance: { agent } }: Trace): string | null {
  const cost = agent.sampling.cost;
  return typeof cost === 'string' && cost.startsWith(UNPRICED) ? (LOGINS.get(agent.name) ?? null) : null;
}
