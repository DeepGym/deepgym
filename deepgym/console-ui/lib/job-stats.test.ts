import { expect, test } from 'bun:test';
import {
  coverage,
  isComputerUse,
  outcome,
  scoreBins,
  sortEpisodes,
  spendText,
  stripLabel,
  TRACE_FILTERS,
  type TraceFilter,
  thumbnailPath,
  traceShown,
  verdictSegments,
  withEpisodes,
} from './job-stats';
import type { JobEnvironmentStats, JobEpisode, JobTotals } from './types';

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

test('coverage: graded once any run is judged, else no verdict once one finished, else not run', () => {
  expect(coverage(stats(1, 1))).toBe('graded');
  expect(coverage(stats(0, 2))).toBe('no-verdict');
  expect(coverage(stats(0, 0))).toBe('not-run');
});

test('score bins hold judged runs only, a 1.0 in the last bin, and never a no-verdict run as 0', () => {
  const runs = [
    run({ score: 0 }),
    run({ score: 0.05 }),
    run({ score: 0.5 }),
    run({ score: 1 }),
    run({ score: null, has_verdict: false, passed: null }),
    run({ score: null, has_verdict: null, status: 'running' }),
  ];

  expect(scoreBins(runs)).toEqual([2, 0, 0, 0, 0, 1, 0, 0, 0, 1]);
});

test('trace filters put each run under one outcome, and search reads errors and ids', () => {
  const unfinished = { has_verdict: null, score: null, passed: null } as const;
  const passed = run({});
  const partial = run({ score: 0.2, passed: false, trace_id: 'abc123' });
  const failed = run({ score: 0, passed: false });
  const noVerdict = run({ score: null, passed: null, has_verdict: false, error_type: 'provider_error' });
  const queued = run({ ...unfinished, status: 'queued', trace_id: null });
  const running = run({ ...unfinished, status: 'running' });
  const cancelled = run({ ...unfinished, status: 'cancelled', trace_id: null });
  const all = [passed, partial, failed, noVerdict, queued, running, cancelled];
  const shown = (filter: TraceFilter, query = '') => all.filter((item) => traceShown(item, filter, query));

  expect(shown('all')).toEqual(all);
  expect(shown('pass')).toEqual([passed]);
  // A run that earned part of the score is not a failure here either: it is its own filter.
  expect(shown('partial')).toEqual([partial]);
  expect(shown('fail')).toEqual([failed]);
  // Not finished: still queued or running, or cancelled before it could finish.
  expect(shown('pending')).toEqual([queued, running, cancelled]);
  // Each run the API lists is under one filter, never two. It leaves out a run without a verdict,
  // so no filter is for one: such a run is under All alone.
  const filtered = TRACE_FILTERS.flatMap((filter) => (filter === 'all' ? [] : shown(filter)));
  expect(filtered).toEqual(all.filter((item) => item !== noVerdict));
  expect(shown('all', 'PROVIDER')).toEqual([noVerdict]);
  expect(shown('all', 'abc1')).toEqual([partial]);
});

const NO_VERDICT = { score: null, passed: null, has_verdict: false } as const;

test('an episode is a pass, a partial, a fail, no verdict or pending, and no verdict is never a fail', () => {
  expect(outcome(run({}))).toBe('pass');
  expect(outcome(run({ score: 0.4, passed: false }))).toBe('partial');
  expect(outcome(run({ score: 0, passed: false }))).toBe('fail');
  expect(outcome(run({ ...NO_VERDICT, error_type: 'sandbox_error' }))).toBe('no-verdict');
  // A sandbox failure that ended the episode as "failed" still has no verdict.
  expect(outcome(run({ ...NO_VERDICT, status: 'failed' }))).toBe('no-verdict');
  expect(outcome(run({ status: 'queued', has_verdict: null, score: null, passed: null }))).toBe('pending');
  expect(outcome(run({ status: 'cancelled', has_verdict: null, score: null, passed: null }))).toBe('pending');
});

/** Totals of ten episodes: `judged` with a verdict, `noVerdict` without, the rest not finished. */
const totals = (
  judged: number,
  passed: number,
  noVerdict: number,
  extra: Partial<JobTotals> = {},
): JobTotals => ({
  episode_count: 10,
  finished: judged + noVerdict,
  running: 0,
  queued: 10 - judged - noVerdict,
  cancelled: 0,
  judged,
  passed,
  no_verdict: noVerdict,
  mean_score: judged ? passed / judged : null,
  pass_at_1: judged ? passed / judged : null,
  ...extra,
});

test('the verdict strip keeps no verdict and not finished apart from failures', () => {
  expect(verdictSegments(totals(6, 4, 3))).toEqual([
    { kind: 'pass', count: 4 },
    { kind: 'fail', count: 2 },
    { kind: 'no-verdict', count: 3 },
    { kind: 'pending', count: 1 },
  ]);
  // Nothing judged: no fail segment at all, only what has no verdict and what has not finished.
  expect(verdictSegments(totals(0, 0, 7))).toEqual([
    { kind: 'no-verdict', count: 7 },
    { kind: 'pending', count: 3 },
  ]);
  expect(verdictSegments(totals(10, 10, 0))).toEqual([{ kind: 'pass', count: 10 }]);
});

test('partial is split from fail only when its count is known: sent, or counted from the episodes', () => {
  const split = [
    { kind: 'pass', count: 4 },
    { kind: 'partial', count: 1 },
    { kind: 'fail', count: 1 },
    { kind: 'pending', count: 4 },
  ];
  expect(verdictSegments(totals(6, 4, 0, { partial: 1 }))).toEqual(split);

  // A score above 0 that did not pass is partial; a no-verdict episode is never counted as one.
  const episodes = [
    run({}),
    run({ score: 0.4, passed: false }),
    run({ score: 0, passed: false }),
    run({ ...NO_VERDICT }),
  ];
  expect(verdictSegments(withEpisodes(totals(6, 4, 0), episodes))).toEqual(split);
  // What the server sent wins over what the page counts.
  const sent = totals(6, 4, 1, { partial: 2, no_verdict_reasons: [{ error_type: 'setup_error', count: 1 }] });
  expect(withEpisodes(sent, episodes)).toEqual(sent);
});

test('reasons for no verdict count each error type, most frequent first', () => {
  const episodes = [
    run({ ...NO_VERDICT, error_type: 'sandbox_error' }),
    run({ ...NO_VERDICT, error_type: 'provider_error' }),
    run({ ...NO_VERDICT, error_type: 'provider_error' }),
    run({ ...NO_VERDICT, error_type: null }),
    // Judged or not finished: neither has a reason to give.
    run({ score: 0, passed: false, error_type: 'timeout' }),
    run({ status: 'running', has_verdict: null, score: null, passed: null }),
  ];
  const reasons = [
    { error_type: 'provider_error', count: 2 },
    { error_type: 'no reason recorded', count: 1 },
    { error_type: 'sandbox_error', count: 1 },
  ];
  // The job page fills them into totals an older server sent without them, in the shape the
  // server sends them.
  expect(withEpisodes(totals(1, 0, 4), episodes).no_verdict_reasons).toEqual(reasons);
});

test('the strip reads in words, with the reasons, and never calls a missing verdict failed', () => {
  // The reasons as the server sends them, a list of error types and counts.
  const sent = [
    { error_type: 'provider_error', count: 2 },
    { error_type: 'sandbox_error', count: 1 },
  ];
  expect(stripLabel(totals(6, 4, 3, { partial: 0, no_verdict_reasons: sent }))).toBe(
    '4 passed, 2 failed, 3 no verdict (provider_error 2, sandbox_error 1), 1 not finished',
  );
  expect(stripLabel(totals(6, 4, 0, { partial: 1 }))).toBe('4 passed, 1 partial, 1 failed, 4 not finished');
  // The jobs list gets no reasons yet: the count still stands on its own.
  expect(stripLabel(totals(0, 0, 2))).toBe('2 no verdict, 8 not finished');
  expect(stripLabel(totals(0, 0, 10))).not.toMatch(/fail/);
});

test('without a partial count the strip says "did not pass", which is true of a partial run too', () => {
  // The jobs list gets no partial count, so the two runs here may be partial on the job's own page.
  const sent = totals(6, 4, 3);
  expect(stripLabel(sent)).toBe('4 passed, 2 did not pass, 3 no verdict, 1 not finished');
  // The job page counts them from its episodes, and then says which is which.
  const episodes = [run({ score: 0.4, passed: false }), run({ score: 0, passed: false })];
  expect(stripLabel(withEpisodes(sent, episodes))).toBe(
    '4 passed, 1 partial, 1 failed, 3 no verdict, 1 not finished',
  );
});

test('sorting never treats a missing score, time or start as zero: it goes last', () => {
  const low = run({
    trace_id: 'low',
    score: 0.1,
    passed: false,
    duration_ms: 50,
    started_at: '2026-10-13T10:02:00Z',
  });
  const high = run({ trace_id: 'high', score: 0.9, duration_ms: 900, started_at: '2026-10-13T10:01:00Z' });
  const none = run({ trace_id: 'none', ...NO_VERDICT, duration_ms: null, started_at: null });
  const ids = (sort: Parameters<typeof sortEpisodes>[1]) =>
    sortEpisodes([none, high, low], sort).map((episode) => episode.trace_id);

  expect(ids('environment')).toEqual(['none', 'high', 'low']);
  expect(ids('score')).toEqual(['low', 'high', 'none']);
  expect(ids('duration')).toEqual(['high', 'low', 'none']);
  expect(ids('newest')).toEqual(['low', 'high', 'none']);
});

test('a thumbnail is the last screen when the step count is known, else the first, and none without a trace', () => {
  expect(thumbnailPath(run({ trace_id: 't9', steps: 12 }))).toBe('/traces/t9/steps/12/screenshot');
  expect(thumbnailPath(run({ trace_id: 't9' }))).toBe('/traces/t9/steps/0/screenshot');
  expect(thumbnailPath(run({ trace_id: null }))).toBeNull();
});

test('only the computer agents make a computer-use job', () => {
  expect(isComputerUse({ agent: 'anthropic-computer' })).toBe(true);
  expect(isComputerUse({ agent: 'openai-computer' })).toBe(true);
  expect(isComputerUse({ agent: 'anthropic-tool' })).toBe(false);
});

test('cost and tokens read not recorded as a dash, never zero, and say when they are a lower bound', () => {
  const usage = {
    input_tokens: 12_000,
    output_tokens: 300,
    cache_read_tokens: 40,
    cache_write_tokens: 5,
    reasoning_tokens: null,
  };
  expect(spendText({})).toEqual({ cost: '-', tokens: '-', recorded: false });
  expect(spendText({ usage: null, cost_usd: null })).toEqual({ cost: '-', tokens: '-', recorded: false });
  expect(spendText({ usage, cost_usd: 1.5 })).toEqual({ cost: '$1.50', tokens: '12.3K', recorded: true });
  // Reasoning is part of output, so it is not added to the total a second time.
  expect(spendText({ usage: { ...usage, reasoning_tokens: 200 } }).tokens).toBe('12.3K');
  // A real zero is a zero: a local run that called no model.
  expect(spendText({ usage: { ...usage, input_tokens: 0, output_tokens: 0 }, cost_usd: 0 }).cost).toBe(
    '$0.00',
  );
  // Some runs kept no usage: what is there is the least it can be, and an unknown cost stays unknown.
  expect(spendText({ usage, cost_usd: 1.5, usage_complete: false })).toEqual({
    cost: 'at least $1.50',
    tokens: 'at least 12.3K',
    recorded: true,
  });
  expect(spendText({ usage, cost_usd: null, usage_complete: false })).toEqual({
    cost: '-',
    tokens: 'at least 12.3K',
    recorded: true,
  });
  // A narrow table cell says the same with a sign; a complete amount and a dash take none.
  expect(spendText({ usage, cost_usd: null, usage_complete: false }, '≥ ')).toEqual({
    cost: '-',
    tokens: '≥ 12.3K',
    recorded: true,
  });
  expect(spendText({ usage, cost_usd: 1.5 }, '≥ ').cost).toBe('$1.50');
});
