/**
 * The API behind an environment's page, for its tests: a single-turn environment with a QA report,
 * two traces and a run of its reference solution, and a computer-use one that nothing has checked
 * or attempted.
 */

import type {
  EnvironmentDetail,
  EnvironmentSummary,
  EnvKind,
  RunPage,
  RunSummary,
  TraceFilePage,
} from '@/lib/types';
import { fakeFetch } from '@/test/dom';
import { PASSING } from '@/test/qa';
import { run } from '@/test/runs';
import { env } from '@/test/runs-page';
import { row, detail as traceDetail, UNJUDGED } from '@/test/traces';

/** An environment as its own page loads it: what the list says of it, then its task and its files. */
export const environment = (
  id: string,
  kind: EnvKind = 'single-turn',
  fields: Partial<EnvironmentDetail> = {},
): EnvironmentDetail => ({
  ...env(id, kind),
  variant: 0,
  task: 'Return the fewest coins.',
  verifier: 'def verify(): ...',
  reference: kind === 'single-turn' ? 'def solve(): ...' : null,
  reference_actions: null,
  allowed_actions: [],
  max_steps: null,
  metadata: {},
  ...fields,
});

const COIN = environment('coin_change', 'single-turn', { name: 'Coin Change' });
const SIGNUP = environment('signup_form', 'computer-use', {
  variants: 2,
  task: 'Sign up as Ada.',
  allowed_actions: ['click', 'done', 'type'],
  max_steps: 20,
  reference_actions: [],
});

/** The registry's list, which says which id a link means. */
export const ENVS: EnvironmentSummary[] = [COIN, SIGNUP];

/** coin_change's two agent attempts: the newer has no verdict, the older failed at 0.50. */
export const TRACES: TraceFilePage = {
  traces: [
    row('t2', { environment: 'coin_change', started_at: '2026-12-01T02:00:00Z', ...UNJUDGED }),
    row('t1', { environment: 'coin_change', started_at: '2026-12-01T01:00:00Z', score: 0.5, passed: false }),
  ],
  total: 2,
  facets: { environments: [], agents: [], models: [] },
  unreadable: 0,
};

/** A run of a reference solution, which passed; of coin_change unless `fields` name another. */
export const referenceRun = (id: string, fields: Partial<RunSummary> = {}): RunSummary => ({
  ...run(id),
  environment: 'coin_change',
  reference: true,
  ...fields,
});

/** The API: both environments, each with its QA reports, traces and runs; `overrides` answer a path their own way. */
export function serve(overrides: Record<string, () => Response> = {}) {
  const routes: Record<string, () => Response> = {
    '/api/environments': () => Response.json(ENVS),
    '/api/environments/coin_change': () => Response.json(COIN),
    '/api/environments/signup_form': () => Response.json(SIGNUP),
    '/api/environments/signup_form?variant=1': () =>
      Response.json({ ...SIGNUP, variant: 1, task: 'Sign up as Bob.' }),
    '/api/qa?environment=coin_change': () => Response.json([PASSING]),
    '/api/qa?environment=signup_form': () => Response.json([]),
    '/api/trace-files?environment=coin_change': () => Response.json(TRACES),
    '/api/trace-files?environment=signup_form': () =>
      Response.json({ ...TRACES, traces: [], total: 0 } satisfies TraceFilePage),
    '/api/trace-files/t1': () => Response.json(traceDetail('t1', { environment: 'coin_change' })),
    '/api/runs': () => Response.json({ runs: [referenceRun('r1')], total: 1 } satisfies RunPage),
    ...overrides,
  };
  fakeFetch((url) => routes[url]?.());
}
