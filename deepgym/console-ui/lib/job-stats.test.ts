import { expect, test } from 'bun:test';
import { coverage, rewardBins, traceShown } from './job-stats';
import type { JobEnvironmentStats, JobEpisode } from './types';

const stats = (judged: number, noVerdict: number): JobEnvironmentStats => ({
  environment: 'e',
  episode_count: 2,
  finished: judged + noVerdict,
  running: 0,
  queued: 0,
  cancelled: 0,
  judged,
  passed: 0,
  no_verdict: noVerdict,
  mean_score: null,
  pass_at_1: null,
});

const run = (fields: Partial<JobEpisode>): JobEpisode => ({
  environment: 'sorting',
  repeat: 0,
  status: 'completed',
  trace_id: 't1',
  termination: 'completed',
  score: 1,
  passed: true,
  error_type: null,
  error: null,
  duration_ms: 10,
  started_at: null,
  finished_at: null,
  has_verdict: true,
  ...fields,
});

test('coverage: scored once any run is judged, else no verdict once one finished, else not run', () => {
  expect(coverage(stats(1, 1))).toBe('scored');
  expect(coverage(stats(0, 2))).toBe('no-verdict');
  expect(coverage(stats(0, 0))).toBe('not-run');
});

test('reward bins hold judged runs only, a 1.0 in the last bin, and never a no-verdict run as 0', () => {
  const runs = [
    run({ score: 0 }),
    run({ score: 0.05 }),
    run({ score: 0.5 }),
    run({ score: 1 }),
    run({ score: null, has_verdict: false, passed: null }),
    run({ score: null, has_verdict: null, status: 'running' }),
  ];

  expect(rewardBins(runs)).toEqual([2, 0, 0, 0, 0, 1, 0, 0, 0, 1]);
});

test('trace filters split passed, failed and no verdict, and search reads errors and ids', () => {
  const passed = run({});
  const failed = run({ score: 0.2, passed: false, trace_id: 'abc123' });
  const noVerdict = run({ score: null, passed: null, has_verdict: false, error_type: 'provider_error' });
  const queued = run({ status: 'queued', has_verdict: null, score: null, passed: null, trace_id: null });
  const all = [passed, failed, noVerdict, queued];

  expect(all.filter((item) => traceShown(item, 'all', ''))).toEqual(all);
  expect(all.filter((item) => traceShown(item, 'passed', ''))).toEqual([passed]);
  expect(all.filter((item) => traceShown(item, 'failed', ''))).toEqual([failed]);
  expect(all.filter((item) => traceShown(item, 'no-verdict', ''))).toEqual([noVerdict]);
  expect(all.filter((item) => traceShown(item, 'all', 'PROVIDER'))).toEqual([noVerdict]);
  expect(all.filter((item) => traceShown(item, 'all', 'abc1'))).toEqual([failed]);
});
