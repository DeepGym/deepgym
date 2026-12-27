/** The status badge of a build: its words and its color, which only the gate's verdicts make green or red. */

import { afterEach, expect, test } from 'bun:test';
import { cleanup, render } from '@/test/dom';
import { BuildStatusBadge } from './build-status-badge';
import { BUILD_STATUSES } from './types';

afterEach(cleanup);

/** A status as the badge shows it: its words, then its tone. */
async function shown(status: string) {
  await render(<BuildStatusBadge status={status} />);
  const badge = document.querySelector('[data-tone]');
  const result = [badge?.textContent, badge?.getAttribute('data-tone')];
  cleanup();
  return result;
}

test('green and red are the gate verdicts; a gate that never ran, a crash and a stop have no verdict', async () => {
  const looks = [];
  for (const status of BUILD_STATUSES) looks.push(await shown(status));
  expect(looks).toEqual([
    ['running', 'info'],
    ['gate passed', 'success'],
    ['gate failed', 'danger'],
    ['gate inconclusive', 'warning'],
    ['gate not run', 'neutral'],
    ['agent crashed', 'neutral'],
    ['agent stopped', 'neutral'],
    ['interrupted', 'neutral'],
  ]);
  // A status this page does not know yet is shown as sent, with no verdict's color.
  expect(await shown('gate_queued')).toEqual(['gate queued', 'neutral']);
});
