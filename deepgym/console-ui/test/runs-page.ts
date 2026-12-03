/**
 * The API behind the runs page, for its tests: an environment as a picker lists it, a run just
 * started, a page of runs, and an install where nothing has run yet.
 */

import type { EnvironmentSummary, RunPage, RunSummary } from '@/lib/types';
import { fakeFetch } from '@/test/dom';

export const env = (id: string, kind: EnvironmentSummary['kind'] = 'single-turn'): EnvironmentSummary => ({
  id,
  name: id,
  kind,
  type: 'coding',
  difficulty: 'easy',
  domain: 'coding',
  family: '',
  tags: [],
  variants: 1,
});

/** A run as POST /runs answers with it: queued, in eval group g1, and not yet judged. */
export const created = (id: string, environment: string): RunSummary => ({
  id,
  group_id: 'g1',
  environment,
  mode: 'local',
  provider: 'local',
  reference: true,
  status: 'queued',
  score: null,
  passed: null,
  has_verdict: null,
  error_type: null,
  duration_ms: null,
  created_at: '2026-10-13T10:00:00Z',
  finished_at: null,
  environment_sha256: null,
});

export const page = (runs: RunSummary[], total: number) => Response.json({ runs, total } satisfies RunPage);

/** The API: POST /runs starts one run per environment; none are listed; stats never arrive. */
export function serve() {
  const posts: string[][] = [];
  fakeFetch((url, init) => {
    if (init?.method === 'POST') {
      const { environments }: { environments: string[] } = JSON.parse(String(init.body));
      posts.push(environments);
      return Response.json(environments.map((id, index) => created(`r${index + 1}`, id)));
    }
    if (url.startsWith('/api/environments')) return Response.json([env('echo'), env('reverse')]);
    if (url === '/api/runs/config') return Response.json({ local_custom_code: false });
    if (url.startsWith('/api/runs/stats')) return undefined;
    return page([], 0);
  });
  return posts;
}
