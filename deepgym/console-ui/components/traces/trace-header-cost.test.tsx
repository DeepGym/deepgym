import { afterEach, expect, test } from 'bun:test';
import { CLAUDE_CODE_LOGIN, CODEX_SIGNS_ITS_CALLS, screened } from '@/test/billing';
import { cleanup } from '@/test/dom';
import { bar, show } from '@/test/trace-header';
import { detail, usage } from '@/test/traces';

afterEach(cleanup);

/** The headline's fact that reads `text`, with its words on hover: the innermost span that does. */
const fact = (text: string) =>
  [...document.querySelectorAll('span')].findLast((item) => item.textContent === text);

/** Words a bar must never hold where the cost goes: they read as a failure to record it. */
const NOT_SAID = /not recorded|unknown|n\/a/i;

test('a run on the Claude Code login says so where the cost goes, and on hover that it is not billed per token', async () => {
  await show(screened('claude-code', { unpriced: CLAUDE_CODE_LOGIN }));

  expect(bar()).toContain('·4 steps·4.0s·Claude Code login');
  expect(fact('Claude Code login')?.title).toBe(
    'This run used a Claude Code login, which is not billed per token',
  );
  expect(bar()).not.toMatch(NOT_SAID);
});

test('a run on a login names it even when some model call reported no usage: it covers every call', async () => {
  const cut = screened('claude-code', { unpriced: CLAUDE_CODE_LOGIN });
  cut.trace.usage_complete = false;

  await show(cut);

  expect(bar()).toContain('·4.0s·Claude Code login');
  expect(bar()).not.toContain('incomplete');
});

test('a run billed per token shows its bill', async () => {
  await show(screened('codex', { cost_usd: 2.4 }));

  expect(bar()).toContain('·4 steps·4.0s·$2.40');
});

test.each([
  // Tokens, with no price and no login recorded.
  ['tokens with no price', () => screened('claude-code')],
  ['no tokens', () => detail('bare')],
  // Such a provider has no login the page could name.
  ['a Codex provider that signs its own calls', () => screened('codex', { unpriced: CODEX_SIGNS_ITS_CALLS })],
])(
  'a run whose trace does not say what it cost leaves the cost out, with no word for it: %s',
  async (_, run) => {
    await show(run());

    expect(bar()).toContain('·4 steps·4.0s');
    expect(bar()).not.toMatch(/cost|login|\$/);
    expect(bar()).not.toMatch(NOT_SAID);
  },
);

test('cost reads "incomplete" when some model call reported no usage, never a sum that passes for the bill', async () => {
  const trace = detail('partial');
  trace.trace.usage = usage({ input_tokens: 900, output_tokens: 100 });
  trace.trace.usage_complete = false;
  trace.trace.cost_usd = 0.5;

  await show(trace);

  expect(bar()).toContain('·4.0s·cost incomplete');
  expect(bar()).not.toContain('$');
  expect(fact('cost incomplete')?.title).toBe(
    'Some model calls reported no usage, so part of the bill is unknown',
  );
});
