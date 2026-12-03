import { expect, test } from 'bun:test';
import { at, detail, step, TIMED } from '@/test/traces';
import { axisTicks, finalScoringMs, share, tickLabel, traceTiming } from './timing';

test('splits an episode into measured action time and the gaps nothing measured', () => {
  const { trace } = detail('t1', { finished_at: at(9) }, TIMED);
  const timing = traceTiming(trace);
  expect(timing.steps.map(({ start, duration, gap }) => [start, duration, gap])).toEqual([
    [1000, 500, 1000],
    [4000, 2000, 2500],
    [7000, 1000, 1000],
  ]);
  expect(timing.first).toBe(1000);
  expect(timing.measured).toBe(3500);
  expect(timing.after).toBe(1000);
  expect(timing.total).toBe(9000);
  // Everything outside the actions: the three gaps and the second after the last action.
  expect(timing.unmeasured).toBe(1000 + 2500 + 1000 + 1000);
  expect(timing.measured + timing.unmeasured).toBe(timing.total);
});

test('an action stamped as the episode ends is read as ending with it, so the total stays the recorded one', () => {
  // What a single-turn job writes: its one step stamped when grading ended, lasting what grading took.
  const { trace } = detail('job', { finished_at: at(8) }, [step(1, { timestamp: at(8), duration_ms: 2000 })]);
  const timing = traceTiming(trace);
  expect(timing.total).toBe(8000);
  expect(timing.steps[0].start).toBe(6000);
  expect(timing.first).toBe(6000);
  expect(timing.after).toBe(0);
  expect(timing.measured + timing.unmeasured).toBe(timing.total);
});

test("the final verifier's time is said where the time after the last action can hold it", () => {
  // Stamps as a session writes them, to the microsecond. Read whole they leave 93.0ms after the
  // last action, which holds the 92.5ms the verifier reported for itself.
  const { trace } = detail(
    'session',
    { started_at: '2026-10-01T12:00:00.769127Z', finished_at: '2026-10-01T12:00:05.920931Z' },
    [step(1, { timestamp: '2026-10-01T12:00:05.766303Z', duration_ms: 61.58233294263482 })],
  );
  if (trace.result) trace.result.execution_time_ms = 92.50250004697591;
  const timing = traceTiming(trace);
  expect(timing.after).toBeCloseTo(93.046, 2);
  expect(finalScoringMs(trace, timing)).toBe(92.50250004697591);

  // The same stamps written to the millisecond leave 92.4ms: short of the verifier's time by less
  // than a stamp so written can tell, so it is still said.
  const coarse = detail(
    'coarse',
    { started_at: '2026-10-01T12:00:00.769Z', finished_at: '2026-10-01T12:00:05.920Z' },
    [step(1, { timestamp: '2026-10-01T12:00:05.766Z', duration_ms: 61.58233294263482 })],
  ).trace;
  if (coarse.result) coarse.result.execution_time_ms = 92.50250004697591;
  expect(traceTiming(coarse).after).toBeCloseTo(92.418, 2);
  expect(finalScoringMs(coarse, traceTiming(coarse))).toBe(92.50250004697591);

  // A single-turn job grades inside its one action: no time is left after it, so none is said.
  const job = detail('job', { finished_at: at(8) }, [step(1, { timestamp: at(8), duration_ms: 2000 })]).trace;
  if (job.result) job.result.execution_time_ms = 2000;
  expect(finalScoringMs(job, traceTiming(job))).toBeNull();
});

test('a running episode ends at its last action, and clock jitter never makes negative gaps', () => {
  const { trace } = detail('t2', { finished_at: null }, [
    step(1, { timestamp: at(1), duration_ms: 3000 }),
    // Stamped before the previous action ended.
    step(2, { timestamp: at(3), duration_ms: 500 }),
  ]);
  const timing = traceTiming(trace);
  expect(timing.steps[1].start).toBe(4000);
  expect(timing.steps[1].gap).toBe(0);
  expect(timing.after).toBeNull();
  expect(timing.total).toBe(4500);
  expect(timing.unmeasured).toBe(1000);
});

test('no steps: nothing is measured', () => {
  const { trace } = detail('t3', {}, []);
  const timing = traceTiming(trace);
  expect(timing.measured).toBe(0);
  expect(timing.first).toBe(0);
  // Start to finish (four seconds in the fixture), none of it inside an action.
  expect(timing.unmeasured).toBe(timing.total);
});

test('a share of nothing is 0%, never a division by zero', () => {
  expect(share(1, 4)).toBe('25%');
  expect(share(1, 0)).toBe('0%');
});

test('an axis is marked in round steps, at most four after its 0, whatever its length', () => {
  const MINUTE = 60_000;
  const HOUR = 60 * MINUTE;
  expect(axisTicks(9180)).toEqual([0, 2000, 4000, 6000, 8000]);
  // One more millisecond of length would make a fifth mark, so the step grows.
  expect(axisTicks(9999)).toEqual([0, 2000, 4000, 6000, 8000]);
  expect(axisTicks(10_000)).toEqual([0, 5000, 10_000]);
  expect(axisTicks(450)).toEqual([0, 100, 200, 300, 400]);
  expect(axisTicks(90 * MINUTE)).toEqual([0, 30 * MINUTE, HOUR, 90 * MINUTE]);
  // Longer than the listed steps reach: whole hours.
  expect(axisTicks(7 * HOUR)).toEqual([0, 2 * HOUR, 4 * HOUR, 6 * HOUR]);
  expect(axisTicks(10 * HOUR)).toEqual([0, 3 * HOUR, 6 * HOUR, 9 * HOUR]);
  // No time at all: the 0 alone.
  expect(axisTicks(0)).toEqual([0]);
});

test('a mark is named in the largest unit that keeps it short', () => {
  expect([0, 500, 1500, 2000, 60_000, 90_000, 3_600_000, 5_400_000].map(tickLabel)).toEqual([
    '0',
    '500ms',
    '1.5s',
    '2s',
    '1m',
    '1.5m',
    '1h',
    '90m',
  ]);
});
