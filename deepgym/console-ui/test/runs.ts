import type { RunDetail } from '@/lib/types';

/** Wire-shaped runs for the run page's tests. */

export const run = (id: string): RunDetail => ({
  id,
  group_id: `group-${id}`,
  environment: 'echo',
  mode: 'local',
  provider: 'local',
  reference: false,
  status: 'completed',
  score: 1,
  passed: true,
  has_verdict: true,
  error_type: null,
  duration_ms: 10,
  created_at: '2026-10-13T10:00:00Z',
  finished_at: '2026-10-13T10:00:01Z',
  environment_sha256: null,
  solution: 'print(1)',
  error: null,
  result: null,
});

/** What the API sends for a run nothing judged: no score, no pass, and why. */
export const noVerdict = (error_type: string) => ({
  score: null,
  passed: null,
  has_verdict: false,
  error_type,
});
