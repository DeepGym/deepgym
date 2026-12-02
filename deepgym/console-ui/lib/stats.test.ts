import { expect, test } from 'bun:test';
import {
  delta,
  etaNote,
  judgedPassRate,
  medianDuration,
  noVerdictShare,
  parseRange,
  worstFirst,
} from './stats';
import type { RunSummary, RunTotals } from './types';

const totals = (runs: number, finished: number, passed: number, noVerdict = 0): RunTotals => ({
  runs,
  finished,
  passed,
  errors: noVerdict,
  mean_score: null,
  mean_duration_ms: null,
  judged_count: finished - noVerdict,
  no_verdict_count: noVerdict,
  judged_mean_score: null,
});

test('deltas are coloured by improvement, not by sign', () => {
  expect(delta(0.8, 0.7, 'rate', 'higher')).toEqual({ change: '+10 pts', tone: 'good' });
  expect(delta(0.6, 0.7, 'rate', 'higher')).toEqual({ change: '-10 pts', tone: 'bad' });
  expect(delta(12, 10, 'count', 'lower')).toEqual({ change: '+20%', tone: 'bad' });
  expect(delta(8, 10, 'count', 'lower')).toEqual({ change: '-20%', tone: 'good' });
  expect(delta(112, 100, 'count', 'neither')).toEqual({ change: '+12%', tone: 'neutral' });
  expect(delta(0.9, 0.85, 'score', 'higher')).toEqual({ change: '+0.05', tone: 'good' });
});

test('no change, a zero baseline and unknown sides', () => {
  expect(delta(5, 5, 'count', 'lower')).toEqual({ change: 'no change', tone: 'neutral' });
  expect(delta(0.701, 0.7, 'rate', 'higher')).toEqual({ change: 'no change', tone: 'neutral' });
  expect(delta(3, 0, 'count', 'lower')).toEqual({ change: '+3', tone: 'bad' });
  expect(delta(null, 0.5, 'rate', 'higher')).toBeNull();
  expect(delta(0.5, null, 'rate', 'higher')).toBeNull();
});

test('range from the URL falls back to 7d', () => {
  expect(parseRange('24h')).toBe('24h');
  expect(parseRange('30d')).toBe('30d');
  expect(parseRange(null)).toBe('7d');
  expect(parseRange('toString')).toBe('7d');
});

test('the pass rate is of the judged runs: one without a verdict is left out, never counted as failed', () => {
  expect(judgedPassRate(totals(5, 4, 3))).toBe(0.75);
  // Two more runs that broke their verifier leave the rate where it was.
  expect(judgedPassRate(totals(8, 8, 6))).toBe(0.75);
  expect(judgedPassRate(totals(10, 10, 6, 2))).toBe(0.75);
  expect(noVerdictShare(totals(10, 10, 6, 2))).toBe(0.2);
  // Before any run was judged there is no rate.
  expect(judgedPassRate(totals(2, 0, 0))).toBeNull();
  expect(judgedPassRate(totals(2, 2, 0, 2))).toBeNull();
});

test('worst judged pass rate first, nothing judged last, ties by most runs', () => {
  const rows = [
    { ...totals(4, 4, 4), environment: 'healthy' },
    { ...totals(2, 0, 0), environment: 'pending' },
    { ...totals(6, 6, 0, 6), environment: 'no-verdict-only' },
    { ...totals(3, 2, 1), environment: 'half-small' },
    { ...totals(9, 4, 2), environment: 'half-big' },
    { ...totals(5, 5, 0), environment: 'broken' },
  ];
  expect(worstFirst(rows).map((row) => row.environment)).toEqual([
    'broken',
    'half-big',
    'half-small',
    'healthy',
    'no-verdict-only',
    'pending',
  ]);
});

test('median duration of earlier runs ignores missing durations', () => {
  const runs = (durations: (number | null)[]) =>
    durations.map((duration_ms) => ({ duration_ms }) as RunSummary);
  expect(medianDuration(runs([300, 100, null, 200]))).toBe(200);
  expect(medianDuration(runs([100, 400]))).toBe(250);
  expect(medianDuration(runs([null]))).toBeNull();
});

test('eta note counts down, then admits it is slow', () => {
  expect(etaNote(2000, 8000)).toBe('About 6.0s left');
  expect(etaNote(9000, 8000)).toBe('Taking longer than usual (typically 8.0s)');
  expect(etaNote(1000, null)).toBe('No earlier runs of this environment to estimate from');
});
