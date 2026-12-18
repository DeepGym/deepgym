import { expect, test } from 'bun:test';
import type { CaseResult, RunSummary } from './types';
import {
  caseReason,
  countVerdicts,
  evalHeadline,
  failuresFirst,
  fullMarks,
  isActive,
  runTaskStatus,
  scoreTone,
  verdictLine,
} from './verdict';

/** A run as the API lists it: `has_verdict` is unknown in flight, then whether anything judged it. */
function run(id: string, created_at: string, extra: Partial<RunSummary> = {}): RunSummary {
  const fields = {
    id,
    group_id: 'g',
    environment: `env-${id}`,
    mode: 'local',
    provider: 'local',
    reference: true,
    status: 'completed',
    score: 1,
    passed: true,
    error_type: null,
    duration_ms: 10,
    created_at,
    finished_at: created_at,
    environment_sha256: null,
    ...extra,
  } satisfies Omit<RunSummary, 'has_verdict'>;
  return { ...fields, has_verdict: isActive(fields) ? null : fields.passed !== null };
}

test('failures first, then inconclusive, in-flight and passed, keeping order within each status', () => {
  const rows = [
    { key: 'a', status: 'done' },
    { key: 'b', status: 'failed' },
    { key: 'c', status: 'running' },
    { key: 'd', status: 'failed' },
    { key: 'e', status: 'queued' },
    { key: 'g', status: 'inconclusive' },
  ] as const;
  const sorted = failuresFirst([...rows], (row) => row.status);
  expect(sorted.map((row) => row.key)).toEqual(['b', 'd', 'g', 'c', 'e', 'a']);
});

test('a verdict line counts what passed, whatever the verdict, and says so', () => {
  // A failed run of 25 cases, 8 of them right: never "17 of 25", which reads either way.
  expect(verdictLine('Run', false, 8, 25, 'case')).toBe('Run failed: 8 of 25 cases passed');
  expect(verdictLine('Run', true, 25, 25, 'case')).toBe('Run passed: 25 of 25 cases passed');
  // A verifier may pass a run with a case wrong, or fail one with every case right.
  expect(verdictLine('Run', true, 8, 10, 'case')).toBe('Run passed: 8 of 10 cases passed');
  expect(verdictLine('Run', false, 10, 10, 'case')).toBe('Run failed: 10 of 10 cases passed');
  expect(verdictLine('Run', false, 0, 1, 'case')).toBe('Run failed: 0 of 1 case passed');
  // Both counts written the same way.
  expect(verdictLine('Run', false, 1234, 1500, 'case')).toBe('Run failed: 1,234 of 1,500 cases passed');
  expect(verdictLine('Run', false, 0, 0, 'case')).toBe('Run failed');
});

const base: CaseResult = {
  id: 'c1',
  passed: false,
  score: 0,
  input_summary: '[1, 2]',
  expected_summary: '3',
  actual_summary: '4',
  error: null,
  execution_time_ms: 1,
};

test('full marks is a pass at exactly 1: a run failed at 1, or passed just under it, has none', () => {
  const grades = [
    { score: 1, passed: true },
    { score: 1, passed: false },
    { score: 0.996, passed: true },
    { score: null, passed: null },
  ];
  expect(grades.map(fullMarks)).toEqual([true, false, false, false]);
});

test('score bands: good from 0.8, warn from 0.5, bad below', () => {
  expect([1, 0.8, 0.79, 0.5, 0.49, 0].map(scoreTone)).toEqual(['good', 'good', 'warn', 'warn', 'bad', 'bad']);
});

test('case reason prefers the error, then expected vs actual for failures', () => {
  expect(caseReason({ ...base, error: 'ZeroDivisionError' })).toBe('ZeroDivisionError');
  expect(caseReason(base)).toBe('expected 3, got 4');
  expect(caseReason({ ...base, actual_summary: '' })).toBe('expected 3, got nothing');
  expect(caseReason({ ...base, passed: true, actual_summary: '3' })).toBe('3');
  expect(caseReason({ ...base, expected_summary: '' })).toBe('4');
});

test('a run that finished without a verdict is inconclusive with its error, never a failure', () => {
  const unjudged = run('u', '2026-10-13T10:00:00Z', {
    score: null,
    passed: null,
    error_type: 'verifier_error',
  });
  expect(runTaskStatus(unjudged)).toBe('inconclusive');
  const raised = { ...unjudged, status: 'failed' as const, error_type: 'sandbox_error' };
  expect(runTaskStatus(raised)).toBe('inconclusive');
  // The verifier exited with its error code and named no error type: still no verdict.
  expect(runTaskStatus({ ...unjudged, error_type: null })).toBe('inconclusive');
  expect(runTaskStatus(run('f', '2026-10-13T10:00:00Z', { passed: false, score: 0 }))).toBe('failed');
  expect(runTaskStatus(run('p', '2026-10-13T10:00:00Z'))).toBe('done');
  expect(
    runTaskStatus(run('q', '2026-10-13T10:00:00Z', { status: 'queued', score: null, passed: null })),
  ).toBe('queued');
});

const NO_VERDICT = { score: null, passed: null, error_type: 'sandbox_error' } as const;
const at = '2026-10-13T10:00:00Z';

test('an eval counts passed, failed, no verdict and in flight apart', () => {
  const group = [
    run('p', at),
    run('f', at, { score: 0, passed: false }),
    run('u', at, NO_VERDICT),
    run('r', at, { status: 'running', score: null, passed: null }),
  ];
  expect(countVerdicts(group)).toEqual({ passed: 1, failed: 1, noVerdict: 1, active: 1 });
});

test('an eval headline leaves runs with no verdict out of the failures and names them', () => {
  const counts = (passed: number, failed: number, noVerdict: number, active = 0) => ({
    passed,
    failed,
    noVerdict,
    active,
  });
  expect(evalHeadline(counts(2, 0, 0))).toEqual({ passed: true, text: 'Eval passed: 2 of 2 runs passed' });
  expect(evalHeadline(counts(2, 1, 0))).toEqual({ passed: false, text: 'Eval failed: 2 of 3 runs passed' });
  expect(evalHeadline(counts(1, 2, 2))).toEqual({
    passed: false,
    text: 'Eval failed: 1 of 3 graded runs passed, 2 with no verdict',
  });
  // Nothing failed, but not everything was judged: no verdict for the eval either.
  expect(evalHeadline(counts(1, 0, 1))).toEqual({
    passed: null,
    text: 'No eval verdict: 1 of 2 runs have no verdict',
  });
  expect(evalHeadline(counts(0, 0, 3))).toEqual({
    passed: null,
    text: 'No eval verdict: 3 of 3 runs have no verdict',
  });
  expect(evalHeadline(counts(1, 1, 1, 1))).toEqual({
    passed: null,
    text: 'Eval running: 3 of 4 runs done',
  });
  // Every count in a headline is written the same way.
  expect(evalHeadline(counts(1000, 0, 1000, 1000)).text).toBe('Eval running: 2,000 of 3,000 runs done');
  expect(evalHeadline(counts(0, 1000, 1000)).text).toBe(
    'Eval failed: 0 of 1,000 graded runs passed, 1,000 with no verdict',
  );
  expect(evalHeadline(counts(1, 0, 1000)).text).toBe('No eval verdict: 1,000 of 1,001 runs have no verdict');
});
