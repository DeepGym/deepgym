/** What a run's model calls were billed to, as its trace records it. */

import type { Trace } from './types';

/**
 * How `deepgym screen` records a run whose credential has no per-token price: `cost` in the agent's
 * sampling reads `unknown: ` and then why (src/deepgym/screen_runner.py).
 */
const UNPRICED = 'unknown: ';

/**
 * The plan behind such a run, by the agent that ran it. Claude Code has no per-token price only on
 * the host's login, which is billed to its plan. Codex is not here: DeepGym refuses its ChatGPT
 * login for a run, so an unpriced Codex run used a model provider that signs its own calls, and
 * that is no plan.
 */
const PLANS = new Map([['claude-code', 'Claude Code plan']]);

/**
 * The plan a run's model calls were billed to, such as "Claude Code plan"; null for a run billed per
 * token, and for one whose trace does not say.
 */
export function billedPlan({ provenance: { agent } }: Trace): string | null {
  const cost = agent.sampling.cost;
  return typeof cost === 'string' && cost.startsWith(UNPRICED) ? (PLANS.get(agent.name) ?? null) : null;
}
