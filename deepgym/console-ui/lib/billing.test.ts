import { expect, test } from 'bun:test';
import { CLAUDE_CODE_LOGIN, CODEX_SIGNS_ITS_CALLS, screened } from '@/test/billing';
import { detail } from '@/test/traces';
import { billedPlan } from './billing';

test('a Claude Code run on the host login was billed to its plan', () => {
  expect(billedPlan(screened('claude-code', { unpriced: CLAUDE_CODE_LOGIN }).trace)).toBe('Claude Code plan');
});

test('a Codex run is billed to no plan: per token on a key, and its own way on a provider that signs its calls', () => {
  expect(billedPlan(screened('codex', { cost_usd: 2.4 }).trace)).toBeNull();
  expect(billedPlan(screened('codex', { unpriced: CODEX_SIGNS_ITS_CALLS }).trace)).toBeNull();
});

test('a trace that does not say how it was billed names no plan', () => {
  // An old trace, with no cost in its sampling.
  expect(billedPlan(detail('old').trace)).toBeNull();
  // Claude Code on a key, which reports its own cost.
  expect(billedPlan(screened('claude-code', { cost_usd: 0.8 }).trace)).toBeNull();
  // A cost a caller wrote in its own sampling is no note of a screen's.
  const own = screened('claude-code');
  own.trace.provenance.agent.sampling.cost = 'low';
  expect(billedPlan(own.trace)).toBeNull();
});
