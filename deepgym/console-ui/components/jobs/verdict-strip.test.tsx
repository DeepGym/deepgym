import { afterEach, expect, test } from 'bun:test';
import { cleanup, pageText, render } from '@/test/dom';
import { job } from '@/test/jobs-page';
import { VerdictStrip } from './verdict-strip';

afterEach(cleanup);

// In the jobs table the strip is 40px wide. Drawn with the wide bar's 2px gaps and 4px least
// share, a job of 97 passes and three single runs would show its passes as about half of it.
test('the strip is the narrow bar, so three single runs leave 97 passes their room', async () => {
  const totals = job('j1', { episode_count: 100, finished: 99, judged: 98, passed: 97, no_verdict: 1 });
  await render(<VerdictStrip totals={totals} className="w-10" />);

  const bar = document.querySelector('[role="img"]');
  expect(bar?.getAttribute('aria-label')).toBe('97 passed, 1 did not pass, 1 no verdict, 1 not finished');
  expect(bar?.className).toContain('gap-px');
  expect(bar?.className).toContain('w-10');
  expect([...(bar?.children ?? [])].map((share) => share.className.includes('min-w-0.5'))).toEqual([
    true,
    true,
    true,
    true,
  ]);
  expect(pageText()).toBe('98 graded, 1 no verdict');
});
