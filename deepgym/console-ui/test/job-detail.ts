/**
 * The job page's own small job, j1, and the API that serves it. Its totals are written by hand, so
 * a test can change one field of it; the jobs in `jobs.ts` are counted from their runs.
 */

import type { JobDetail, JobEnvironmentStats, JobEpisode } from '@/lib/types';
import { fakeFetch } from '@/test/dom';

export const run = (environment: string, repeat: number, fields: Partial<JobEpisode>): JobEpisode => ({
  environment,
  repeat,
  status: 'completed',
  trace_id: `${environment}-${repeat}`,
  termination: 'completed',
  score: 1,
  passed: true,
  error_type: null,
  error: null,
  duration_ms: 1200,
  started_at: '2026-10-13T10:00:00Z',
  finished_at: '2026-10-13T10:00:01Z',
  has_verdict: true,
  ...fields,
});

const NO_VERDICT = { score: null, passed: null, has_verdict: false, error_type: 'provider_error' } as const;
export const EPISODES = [
  run('sorting', 0, {}),
  run('sorting', 1, { score: 0.4, passed: false }),
  run('two_sum', 0, { ...NO_VERDICT, termination: 'provider_error', error: '529 overloaded' }),
  run('two_sum', 1, { ...NO_VERDICT, status: 'failed', termination: null, error_type: 'sandbox_error' }),
  run('fizzbuzz', 0, { status: 'running', score: null, passed: null, has_verdict: null }),
  run('fizzbuzz', 1, { status: 'queued', score: null, passed: null, has_verdict: null, trace_id: null }),
];

const stats = (environment: string, fields: Partial<JobEnvironmentStats>): JobEnvironmentStats => ({
  environment,
  episode_count: 2,
  finished: 0,
  running: 0,
  queued: 0,
  cancelled: 0,
  judged: 0,
  passed: 0,
  no_verdict: 0,
  mean_score: null,
  pass_at_1: null,
  ...fields,
});

export const JOB: JobDetail = {
  id: 'j1',
  name: 'nightly',
  environments: ['sorting', 'two_sum', 'fizzbuzz'],
  agent: 'anthropic-completion',
  model: 'demo-model-a',
  repeats: 2,
  mode: 'local',
  provider: 'local',
  max_seconds: null,
  created_at: '2026-10-13T10:00:00Z',
  cancelled_at: null,
  status: 'running',
  episode_count: 6,
  finished: 4,
  running: 1,
  queued: 1,
  cancelled: 0,
  judged: 2,
  passed: 1,
  no_verdict: 2,
  mean_score: 0.7,
  pass_at_1: 0.5,
  episodes: EPISODES,
  environment_stats: [
    stats('sorting', { finished: 2, judged: 2, passed: 1, mean_score: 0.7, pass_at_1: 0.5 }),
    stats('two_sum', { finished: 2, no_verdict: 2 }),
    stats('fizzbuzz', { running: 1, queued: 1 }),
  ],
};

/** The API for job j1; cancel answers with the job cancelling. */
export function serve(job: JobDetail = JOB) {
  const cancels: string[] = [];
  let current = job;
  fakeFetch((url, init) => {
    if (init?.method === 'POST') {
      cancels.push(url);
      current = { ...current, status: 'cancelling', cancelled_at: '2026-10-13T10:01:00Z', queued: 0 };
      return Response.json(current);
    }
    return url === '/api/jobs/j1'
      ? Response.json(current)
      : Response.json({ detail: 'Job x not found' }, { status: 404 });
  });
  return cancels;
}
