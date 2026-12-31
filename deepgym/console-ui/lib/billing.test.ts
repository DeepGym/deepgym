import { expect, test } from 'bun:test';
import { CLAUDE_CODE_LOGIN, CODEX_SIGNS_ITS_CALLS, screened } from '@/test/billing';
import { detail } from '@/test/traces';
import { usedLogin } from './billing';

test('a Claude Code run on the host login names that login, in the sandbox and outside it', () => {
  for (const agent of ['claude-code', 'claude-code-outside'] as const) {
    expect(usedLogin(screened(agent, { unpriced: CLAUDE_CODE_LOGIN }).trace)).toBe('Claude Code login');
  }
});

test('a Codex run names no login: it is billed per token on a key, and its own way on a provider that signs its calls', () => {
  expect(usedLogin(screened('codex', { cost_usd: 2.4 }).trace)).toBeNull();
  expect(usedLogin(screened('codex', { unpriced: CODEX_SIGNS_ITS_CALLS }).trace)).toBeNull();
});

test('a trace that does not say how it was billed names no login', () => {
  // An old trace, with no cost in its sampling.
  expect(usedLogin(detail('old').trace)).toBeNull();
  // Claude Code on a key, which reports its own cost.
  expect(usedLogin(screened('claude-code', { cost_usd: 0.8 }).trace)).toBeNull();
  // A cost a caller wrote in its own sampling is no note of a screen's.
  const own = screened('claude-code');
  own.trace.provenance.agent.sampling.cost = 'low';
  expect(usedLogin(own.trace)).toBeNull();
});
