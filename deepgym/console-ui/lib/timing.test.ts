import { expect, test } from 'bun:test';
import { detail, step } from '@/test/traces';
import { traceTiming } from './timing';

const at = (second: number) => `2026-10-01T12:00:0${second}Z`;

test('splits an episode into agent time between actions, action time and final scoring', () => {
  const { trace } = detail('t1', { finished_at: at(9) }, [
    step(1, { timestamp: at(1), duration_ms: 500 }),
    step(2, { timestamp: at(4), duration_ms: 2000 }),
    step(3, { timestamp: at(7), duration_ms: 1000 }),
  ]);
  const timing = traceTiming(trace);
  expect(timing.steps.map(({ agentStart, start }) => [agentStart, start])).toEqual([
    [0, 1000],
    [1500, 4000],
    [6000, 7000],
  ]);
  expect(timing.first).toBe(1000);
  expect(timing.agent).toBe(2500 + 1000);
  expect(timing.environment).toBe(3500);
  expect(timing.after).toBe(1000);
  expect(timing.total).toBe(9000);
  expect(timing.slowest).toBe(1);
});

test('a running episode ends at its last action, and clock jitter never makes negative gaps', () => {
  const { trace } = detail('t2', { finished_at: null }, [
    step(1, { timestamp: at(1), duration_ms: 3000 }),
    // Stamped before the previous action ended.
    step(2, { timestamp: at(3), duration_ms: 500 }),
  ]);
  const timing = traceTiming(trace);
  expect(timing.steps[1].start).toBe(4000);
  expect(timing.agent).toBe(0);
  expect(timing.after).toBeNull();
  expect(timing.total).toBe(4500);
});

test('no steps: nothing is slowest', () => {
  const { trace } = detail('t3', {}, []);
  expect(traceTiming(trace).slowest).toBe(-1);
});
