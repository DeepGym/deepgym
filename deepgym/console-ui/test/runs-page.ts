/**
 * The API behind the runs page, for its tests: an environment as a picker lists it, a run just
 * started, a page of runs, and an install where nothing has run yet.
 */

import type { AttemptPage, AttemptRow, EnvironmentSummary, RunPage, RunSummary } from '@/lib/types';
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

/** A run as the list shows it: a model's trace that passed, unless `fields` say otherwise. */
export const attempt = (id: string, environment: string, fields: Partial<AttemptRow> = {}): AttemptRow => ({
  id: `trace:${id}`,
  solver: { kind: 'model', agent: 'react-shell', model: 'demo-model', id: 'react-shell demo-model' },
  environment,
  title: environment,
  status: 'completed',
  provider: 'local',
  verdict: 'pass',
  has_verdict: true,
  score: 1,
  passed: true,
  error_type: null,
  steps: 4,
  duration_ms: 900,
  started_at: '2026-10-13T10:00:00Z',
  trace_id: id,
  run_id: null,
  group_id: null,
  ...fields,
});

/** A solution run as the list shows it: the reference's, queued in eval group g1. */
export const solutionRun = (id: string, environment: string, fields: Partial<AttemptRow> = {}): AttemptRow =>
  attempt(id, environment, {
    id: `run:${id}`,
    solver: { kind: 'reference', agent: null, model: null, id: 'reference' },
    status: 'queued',
    verdict: 'no_verdict',
    has_verdict: false,
    score: null,
    passed: null,
    steps: null,
    duration_ms: null,
    trace_id: null,
    run_id: id,
    group_id: 'g1',
    ...fields,
  });

/** `GET /api/runs` with nothing run: the dialog reads an environment's past runs from it. */
export const noRuns = () => Response.json({ runs: [], total: 0 } satisfies RunPage);

/** A page of the list, with the count of each kind of run; every one a model's unless `counts` say otherwise. */
export const page = (
  attempts: AttemptRow[],
  total = attempts.length,
  counts: AttemptPage['counts'] = { model: total, reference: 0, pasted: 0 },
) =>
  Response.json({
    attempts,
    total,
    counts,
    conflicts: [],
    unreadable: [],
    unreadable_files: 0,
  } satisfies AttemptPage);

/** The API: POST /runs starts one run per environment; none are listed. */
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
    return url.startsWith('/api/runs?') ? noRuns() : page([]);
  });
  return posts;
}

/** Answer the runs list (`/api/attempts`) with `answer` and record each request for it. */
export function list(answer: (url: string) => Response) {
  const requested: string[] = [];
  fakeFetch((url) => {
    if (!url.startsWith('/api/attempts?')) return undefined;
    requested.push(url);
    return answer(url);
  });
  return requested;
}
