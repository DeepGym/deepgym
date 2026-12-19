import { expect, test } from 'bun:test';
import type { TraceRow } from '@/lib/types';
import { referenceRun } from '@/test/environment-detail';
import { report } from '@/test/qa';
import { noVerdict } from '@/test/runs';
import { env } from '@/test/runs-page';
import { row } from '@/test/traces';
import {
  agentRuns,
  attemptsByEnvironment,
  idsByName,
  lastJudged,
  latestReports,
  rankSolvers,
  sampleTrace,
  yourGyms,
} from './evidence';

const trace = (id: string, environment: string, at: string, extra: Partial<TraceRow> = {}): TraceRow =>
  row(id, { environment, model: 'model-a', started_at: at, ...extra });

const NO_VERDICT = { has_verdict: false, verdict: 'no_verdict', score: null, passed: null } as const;

test('a trace counts for the registry id it names or its unique folder; any other name keys its own gym', () => {
  const ids = ['cyber/web_path', 'a/twin', 'b/twin', 'coin_change'];
  const attempts = attemptsByEnvironment(
    ids,
    [
      trace('t1', 'web_path', '2026-12-01T01:00:00Z'),
      trace('t2', 'twin', '2026-12-01T02:00:00Z'),
      trace('t3', 'a/twin', '2026-12-01T03:00:00Z'),
      trace('t4', 'unknown', '2026-12-01T04:00:00Z'),
      // A trace that names no gym counts for none.
      trace('t5', '', '2026-12-01T06:00:00Z', { environment: null }),
    ],
    [referenceRun('r1', { environment: 'unknown', created_at: '2026-12-01T05:00:00Z' })],
  );
  expect([...attempts.keys()]).toEqual([...ids, 'twin', 'unknown']);
  expect(attempts.get('cyber/web_path')?.map((a) => a.trace_id)).toEqual(['t1']);
  expect(attempts.get('a/twin')?.map((a) => a.trace_id)).toEqual(['t3']);
  expect(attempts.get('b/twin')).toEqual([]);
  expect(attempts.get('coin_change')).toEqual([]);
  // A folder two ids share counts for neither, so it stays a gym of its own, as one outside the registry.
  expect(attempts.get('twin')?.map((a) => a.trace_id)).toEqual(['t2']);
  expect(attempts.get('unknown')?.map((a) => a.href)).toEqual([
    '/runs/detail/?id=r1',
    '/traces/detail/?id=t4',
  ]);

  // A link reads the same way: the folder alone stands for the one id that owns it.
  const named = idsByName(ids);
  expect(named.get('web_path')).toBe('cyber/web_path');
  expect(named.get('a/twin')).toBe('a/twin');
  expect(named.get('twin')).toBeUndefined();
  expect(named.get('unknown')).toBeUndefined();
});

test('a QA report counts for the id its name stands for, as a trace does, and the newest wins', () => {
  const ids = ['local/word_count', 'a/twin', 'b/twin', 'coin_change'];
  // Newest first, as the server lists them. An approval names the folder it was given.
  const reports = [
    report('word_count', []),
    report('local/word_count', []),
    report('twin', []),
    report('coin_change', []),
  ];
  const latest = latestReports(reports, ids);

  expect(latest.get('local/word_count')).toBe(reports[0]);
  expect(latest.get('coin_change')).toBe(reports[3]);
  // A folder two ids share stands for neither: the report keeps its own name.
  expect(latest.get('twin')).toBe(reports[2]);
  expect(latest.has('a/twin')).toBe(false);
  expect(latest.has('word_count')).toBe(false);
});

test('your gyms are the registered ones, then those runs name outside it, then those only a report names, each once', () => {
  const envs = [env('local/word_count'), env('todo_list')];
  // A folder name two registry entries share stands for neither, so the server may list it as not
  // registered; of your gyms one folder has it, so it is that gym.
  const unregistered = ['notes_gym', 'word_count'];
  const reports = [report('notes_gym', []), report('checked_only', []), report('word_count', [])];

  expect(yourGyms(envs, unregistered, reports)).toEqual([
    'local/word_count',
    'todo_list',
    'notes_gym',
    'checked_only',
  ]);
});

test('attempts are newest first; unfinished runs are left out and a run without a verdict has no score', () => {
  const attempts =
    attemptsByEnvironment(
      ['coin_change'],
      [trace('t1', 'coin_change', '2026-12-01T01:00:00Z')],
      [
        referenceRun('r1', { created_at: '2026-12-01T02:00:00Z', ...noVerdict('sandbox_error') }),
        referenceRun('r2', {
          created_at: '2026-12-01T03:00:00Z',
          status: 'running',
          passed: null,
          score: null,
          has_verdict: null,
        }),
      ],
    ).get('coin_change') ?? [];
  expect(attempts.map((a) => a.href)).toEqual(['/runs/detail/?id=r1', '/traces/detail/?id=t1']);
  expect(attempts[0]).toMatchObject({ has_verdict: false, score: null, error_type: 'sandbox_error' });
  expect(lastJudged(attempts)?.trace_id).toBe('t1');
  expect(sampleTrace(attempts)?.trace_id).toBe('t1');
});

test('the sample trace prefers a pass, then a judged trace, then any trace, never a console run', () => {
  const attempts =
    attemptsByEnvironment(
      ['coin_change'],
      [
        trace('pass', 'coin_change', '2026-12-01T01:00:00Z'),
        trace('fail', 'coin_change', '2026-12-01T02:00:00Z', { score: 0, passed: false }),
        trace('none', 'coin_change', '2026-12-01T03:00:00Z', NO_VERDICT),
      ],
      [referenceRun('r1', { created_at: '2026-12-01T04:00:00Z' })],
    ).get('coin_change') ?? [];
  expect(sampleTrace(attempts)?.trace_id).toBe('pass');
  const failed = attempts.filter((a) => a.trace_id !== 'pass');
  expect(sampleTrace(failed)?.trace_id).toBe('fail');
  const unjudged = failed.filter((a) => a.trace_id !== 'fail');
  expect(sampleTrace(unjudged)?.trace_id).toBe('none');
  expect(sampleTrace(unjudged.filter((a) => a.trace_id === null))).toBeUndefined();
});

test('the leaderboard averages judged attempts only, never counting a missing verdict as 0', () => {
  const attempts =
    attemptsByEnvironment(
      ['coin_change'],
      [
        trace('a1', 'coin_change', '2026-12-01T01:00:00Z', { score: 0.5, passed: false, steps: 2 }),
        trace('a2', 'coin_change', '2026-12-01T02:00:00Z', { ...NO_VERDICT, error_type: 'provider_error' }),
        trace('b1', 'coin_change', '2026-12-01T03:00:00Z', { ...NO_VERDICT, model: 'model-b' }),
      ],
      [referenceRun('r1', { created_at: '2026-12-01T04:00:00Z' })],
    ).get('coin_change') ?? [];
  const rows = rankSolvers(attempts);
  expect(rows.map((row) => [row.solver.kind, row.solver.model, row.mean_score])).toEqual([
    ['reference', null, 1],
    ['model', 'model-a', 0.5],
    ['model', 'model-b', null],
  ]);
  expect(rows[1]).toMatchObject({
    attempts: 2,
    judged: 1,
    passed: 0,
    pass_rate: 0,
    mean_steps: 3,
  });
  expect(rows[2]).toMatchObject({ attempts: 1, judged: 0, pass_rate: null });
});

test('a placeholder 0 on a trace or run without a verdict is never scored, and a pass beside it rates 1', () => {
  const attempts =
    attemptsByEnvironment(
      ['coin_change'],
      [
        trace('pass', 'coin_change', '2026-12-01T01:00:00Z'),
        trace('broken', 'coin_change', '2026-12-01T02:00:00Z', { ...NO_VERDICT, score: 0 }),
      ],
      [referenceRun('r0', { created_at: '2026-12-01T03:00:00Z', ...noVerdict('sandbox_error'), score: 0 })],
    ).get('coin_change') ?? [];
  expect(attempts.map((attempt) => attempt.score)).toEqual([null, null, 1]);
  const [model] = rankSolvers(attempts).filter((row) => row.solver.kind === 'model');
  expect(model).toMatchObject({
    attempts: 2,
    judged: 1,
    passed: 1,
    mean_score: 1,
    pass_rate: 1,
  });
});

test('the last judged run is a traced run: never a console solution run, however new', () => {
  const attempts =
    attemptsByEnvironment(
      ['coin_change'],
      [trace('agent', 'coin_change', '2026-12-01T01:00:00Z', { score: 0.5, passed: false })],
      [referenceRun('r1', { created_at: '2026-12-01T03:00:00Z' })],
    ).get('coin_change') ?? [];
  expect(lastJudged(attempts)?.trace_id).toBe('agent');
  expect(lastJudged(attempts.filter((a) => a.trace_id !== 'agent'))).toBeUndefined();
});

test("no agent name sets a trace apart: every trace is its agent's attempt", () => {
  // The demo seed once wrote each scored solution a second time, as a trace under this name.
  const named = { agent: 'QA control: reference', model: null };
  const attempts =
    attemptsByEnvironment(
      ['coin_change'],
      [
        trace('older', 'coin_change', '2026-12-01T01:00:00Z', { score: 0, passed: false }),
        trace('newer', 'coin_change', '2026-12-01T02:00:00Z', named),
      ],
      [],
    ).get('coin_change') ?? [];
  expect(agentRuns(attempts).map((a) => a.trace_id)).toEqual(['newer', 'older']);
  expect(lastJudged(attempts)?.trace_id).toBe('newer');
  expect(sampleTrace(attempts)?.trace_id).toBe('newer');
});
