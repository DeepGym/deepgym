import { expect, test } from 'bun:test';
import type { CaseResult, RunDetail } from '@/lib/types';
import { EVAL_A, EVAL_B, RUNS } from '@/test/compare-runs';
import { diffCases } from './compare';

const runOf = (group: string, environment: string, nth = 0) =>
  RUNS.filter((run) => run.group_id === group && run.environment === environment)[nth];

test('cases are paired by id, with the ones that changed first', () => {
  expect(diffCases(runOf(EVAL_A, 'merge_intervals'), runOf(EVAL_B, 'merge_intervals'))).toEqual([
    { id: 'touching ends', a: 'pass', b: 'fail', change: 'now fails' },
    { id: 'unsorted input', a: 'pass', b: 'fail', change: 'now fails' },
    { id: 'empty list', a: 'pass', b: 'pass', change: 'same' },
    { id: 'one interval', a: 'pass', b: 'pass', change: 'same' },
    { id: 'nested intervals', a: 'pass', b: 'pass', change: 'same' },
  ]);
  // The other way round, the same two cases are the ones that now pass.
  expect(
    diffCases(runOf(EVAL_B, 'merge_intervals'), runOf(EVAL_A, 'merge_intervals')).map((row) => row.change),
  ).toEqual(['now passes', 'now passes', 'same', 'same', 'same']);
});

const withCases = (run: RunDetail, cases: Partial<CaseResult>[]): RunDetail => ({
  ...run,
  result: run.result && {
    ...run.result,
    cases: cases.map((item) => ({
      id: '',
      passed: true,
      score: 1,
      input_summary: '',
      expected_summary: '',
      actual_summary: '',
      error: null,
      execution_time_ms: 1,
      ...item,
    })),
  },
});

test('a run not judged yet has no case verdicts: its cases read not judged yet, never fail', () => {
  const judged = runOf(EVAL_A, 'merge_intervals');
  // The verifier broke: the stored result keeps placeholder cases that all say failed.
  const broken = withCases(runOf(EVAL_B, 'two_sum', 1), [
    { id: 'empty list', passed: false, score: 0 },
    { id: 'one interval', passed: false, score: 0 },
    { id: 'left behind', passed: false, score: 0 },
  ]);
  expect(broken.passed).toBeNull();

  const rows = diffCases(judged, broken);

  expect(rows.map((row) => row.id)).toEqual([
    'empty list',
    'one interval',
    'touching ends',
    'nested intervals',
    'unsorted input',
    'left behind',
  ]);
  expect(rows.every((row) => row.b === 'not judged yet' && row.change === 'not judged')).toBe(true);
  expect(JSON.stringify(rows)).not.toContain('fail');
  // A sandbox failure leaves no result at all: the judged side's cases still list, unjudged.
  expect(diffCases(judged, runOf(EVAL_B, 'house_robber')).map((row) => row.change)).toEqual(
    Array(5).fill('not judged'),
  );
});

test('the server says which run has a verdict: a placeholder fail on a run nothing judged is not one', () => {
  const judged = runOf(EVAL_A, 'merge_intervals');
  const failed = runOf(EVAL_B, 'merge_intervals');
  expect(failed.passed).toBe(false);
  // Judged, its two broken cases are failures.
  expect(diffCases(judged, failed).map((row) => row.b)).toEqual(['fail', 'fail', 'pass', 'pass', 'pass']);

  // The same stored run with no verdict: its pass flag and its cases still say failed.
  const unjudged: RunDetail = { ...failed, has_verdict: false, error_type: 'verifier_error' };
  const rows = diffCases(judged, unjudged);
  expect(rows.map((row) => [row.id, row.b, row.change])).toEqual(
    ['empty list', 'one interval', 'touching ends', 'nested intervals', 'unsorted input'].map((id) => [
      id,
      'not judged yet',
      'not judged',
    ]),
  );
  expect(JSON.stringify(rows)).not.toContain('fail');
  // On the A side too, and with nothing judged on either side no case flips.
  expect(
    diffCases(unjudged, unjudged).every((row) => row.a === 'not judged yet' && row.b === 'not judged yet'),
  ).toBe(true);

  // A run still queued or running has no verdict yet, and no result to read cases from.
  const running: RunDetail = {
    ...failed,
    status: 'running',
    score: null,
    passed: null,
    has_verdict: null,
    finished_at: null,
    result: null,
  };
  expect(diffCases(judged, running).map((row) => [row.b, row.change])).toEqual(
    Array(5).fill(['not judged yet', 'not judged']),
  );
});

test('a case on one side only is named as such, and unnamed or repeated cases are all kept', () => {
  const a = withCases(runOf(EVAL_A, 'merge_intervals'), [{ id: 'shared' }, { id: 'gone' }, {}, {}]);
  const b = withCases(runOf(EVAL_B, 'merge_intervals'), [
    { id: 'shared', passed: false },
    { id: 'new' },
    { passed: false },
    { id: 'new' },
  ]);
  expect(diffCases(a, b)).toEqual([
    { id: 'shared', a: 'pass', b: 'fail', change: 'now fails' },
    // An unnamed case is known by its place, as the cases table names it.
    { id: 'case 3', a: 'pass', b: 'fail', change: 'now fails' },
    { id: 'gone', a: 'pass', b: 'absent', change: 'only in A' },
    { id: 'case 4', a: 'pass', b: 'absent', change: 'only in A' },
    { id: 'new', a: 'absent', b: 'pass', change: 'only in B' },
    { id: 'new (2)', a: 'absent', b: 'pass', change: 'only in B' },
  ]);
});

test('runs whose verifier reports no cases have nothing to pair', () => {
  expect(diffCases(runOf(EVAL_A, 'coin_change'), runOf(EVAL_B, 'coin_change'))).toEqual([]);
});
