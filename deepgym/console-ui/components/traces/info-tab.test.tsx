import { afterEach, expect, mock, test } from 'bun:test';
import { CLAUDE_CODE_LOGIN, CODEX_SIGNS_ITS_CALLS, screened } from '@/test/billing';
import { cleanup, click, pageText, render } from '@/test/dom';
import { at, detail, TIMED, usage } from '@/test/traces';
import { InfoTab } from './info-tab';

afterEach(cleanup);

/** The headings of the tab's sections, in order. */
const headings = () => [...document.querySelectorAll('h2')].map((heading) => heading.textContent);

test('token counts are exact, their thousands set apart, and a missing one is never 0', async () => {
  const counted = detail('counted');
  counted.trace.usage = usage({
    input_tokens: 1234567,
    output_tokens: 8900,
    reasoning_tokens: 1200,
    cache_read_tokens: 45000,
  });
  await render(<InfoTab detail={counted} selected={0} onSelect={() => {}} withLogs={false} />);

  expect(pageText()).toContain('Input tokens1,234,567');
  expect(pageText()).toContain('Output tokens8,900');
  expect(pageText()).toContain('Of them reasoning1,200');
  expect(pageText()).toContain('Cache read tokens45,000');
  expect(pageText()).toContain('Cache write tokens0');
  // No usage was recorded outside the steps.
  expect(pageText()).toContain('Tokens outside steps-');
});

test.each([
  ['Claude Code plan', () => screened('claude-code', { unpriced: CLAUDE_CODE_LOGIN })],
  ['$2.40', () => screened('codex', { cost_usd: 2.4 })],
  ['No cost data', () => screened('claude-code')],
  ['No cost data', () => screened('codex', { unpriced: CODEX_SIGNS_ITS_CALLS })],
])(
  'the cost is the plan the run was billed to, its bill, or that the trace has neither: %s',
  async (said, run) => {
    await render(<InfoTab detail={run()} selected={0} onSelect={() => {}} withLogs={false} />);

    expect(pageText()).toContain(`Cost${said}`);
  },
);

test('where the time went is the end of the tab, and a step picked there is picked on the page', async () => {
  const onSelect = mock();
  const timed = detail('timed', { finished_at: at(9) }, TIMED);
  await render(<InfoTab detail={timed} selected={0} onSelect={onSelect} withLogs={false} />);

  expect(headings()).toEqual(['Trace', 'Environment', 'Agent', 'Run', 'Usage', 'Timing', 'Slowest steps']);
  // The one place the page says "not measured": the step list and the Screen tab leave it out.
  expect(pageText()).toContain('Not measured5.5s');
  const slowest = [...document.querySelectorAll('section[aria-label="Slowest steps"] button')];
  expect(slowest.map((row) => row.getAttribute('aria-current'))).toEqual([null, null, 'step']);
  await click(slowest[0]);
  expect(onSelect).toHaveBeenCalledWith(1);
});

test('the logs go after the timing only where the page has no Logs tab to hold them', async () => {
  const failed = detail('failed', { error: 'sandbox died' });
  const { rerender } = await render(<InfoTab detail={failed} selected={0} onSelect={() => {}} withLogs />);

  expect(headings().at(-1)).toBe('Logs');
  expect(document.querySelector('section[aria-label="Logs"]')?.textContent).toContain('sandbox died');

  await rerender(<InfoTab detail={failed} selected={0} onSelect={() => {}} withLogs={false} />);
  expect(headings()).not.toContain('Logs');
});
