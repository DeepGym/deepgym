import { afterEach, expect, test } from 'bun:test';
import { cleanup, render, ZERO_OR_FAIL } from '@/test/dom';
import { board, pasted, reference } from '@/test/leaderboard';
import { LeaderboardKpis } from './leaderboard-kpis';

afterEach(cleanup);

test('the headline picks the best model, not the reference, and counts every attempt', async () => {
  await render(<LeaderboardKpis board={board} />);

  const text = document.body.textContent ?? '';
  expect(text).toContain('Best mean score0.67model-a');
  expect(text).toContain('Best pass@167%model-a');
  expect(text).toContain('Attempts64 traced, 2 direct runs');
  // The API leaves an attempt without a verdict out, so no card counts one.
  expect(text).not.toContain('verdict');
});

test('with no model judged, the headline shows dashes, never a zero score or rate', async () => {
  await render(<LeaderboardKpis board={{ rows: [reference, pasted], unreadable_traces: 0 }} />);

  const text = document.body.textContent ?? '';
  expect(text).toContain('Best mean score-no model judged');
  expect(text).toContain('Best pass@1-no model judged');
  expect(text).not.toMatch(ZERO_OR_FAIL);
});

test('while the board loads, the headline is dashes alone: no count of zero and no "no model judged"', async () => {
  await render(<LeaderboardKpis board={undefined} />);

  expect(document.body.textContent).toBe('Best mean score-Best pass@1-Attempts-');
});
