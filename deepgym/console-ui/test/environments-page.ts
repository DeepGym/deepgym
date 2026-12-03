/**
 * The API behind the environments page, for its tests: three environments, the QA reports of two,
 * the traces of two and one run of a reference solution; and the ids its table lists.
 */

import type { EnvironmentSummary, RunPage, TracePage } from '@/lib/types';
import { bodyRows, fakeFetch } from '@/test/dom';
import { referenceRun } from '@/test/environment-detail';
import { check, report } from '@/test/qa';
import { env } from '@/test/runs-page';
import { row, UNJUDGED } from '@/test/traces';

/** A computer-use environment, in the browser category. */
const browser = (id: string): EnvironmentSummary => ({ ...env(id, 'computer-use'), domain: 'browser' });

const ENVS = [env('coin_change'), browser('signup_form'), browser('todo_list')];

/** The stub earned reward, so the shortcut control fails. */
export const REPORT = report('coin_change', [
  check('reference_passes', 'pass', 'score 1.00'),
  check('empty_fails', 'pass', 'score 0.00'),
  check('stub_fails', 'fail', 'stub scored 0.40'),
]);

/** QA can't check a computer-use environment without an agent: it skips it, which is never a pass. */
const SKIPPED = report('todo_list', [check('skipped', 'skip', 'needs an agent')]);

export const TRACES: TracePage = {
  traces: [
    // The newest attempt at signup_form has no verdict, and its only other one neither.
    row('t2', { environment: 'signup_form', started_at: '2026-12-01T02:00:00Z', ...UNJUDGED }),
    row('t1', { environment: 'signup_form', started_at: '2026-12-01T01:00:00Z', ...UNJUDGED }),
    row('t0', { environment: 'coin_change', started_at: '2026-10-01T00:00:00Z', score: 0.25, passed: false }),
    // A QA control's trace, newer than the agent's: it belongs to the QA gate, never the last run.
    row('c0', {
      environment: 'coin_change',
      agent: 'QA control: shortcut',
      model: null,
      started_at: '2026-11-15T00:00:00Z',
      score: 0,
      passed: false,
    }),
  ],
  total: 4,
  facets: { environments: [], agents: [], models: [] },
  unreadable: 0,
};

/** The API: the environments, their QA reports, traces and runs; `overrides` answer a path their own way. */
export function serve(overrides: Record<string, () => Response> = {}) {
  const routes: Record<string, () => Response> = {
    '/api/environments': () => Response.json(ENVS),
    '/api/qa': () => Response.json([REPORT, SKIPPED]),
    '/api/trace-files': () => Response.json(TRACES),
    '/api/runs': () => Response.json({ runs: [referenceRun('r1')], total: 1 } satisfies RunPage),
    ...overrides,
  };
  fakeFetch((url) => routes[url]?.());
}

/** The id each row of the table shows, in order. */
export const rowIds = () => bodyRows().map((item) => item.querySelector('.font-mono')?.textContent);
