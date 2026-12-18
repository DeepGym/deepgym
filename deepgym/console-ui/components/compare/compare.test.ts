import { expect, test } from 'bun:test';
import type { CompareTask } from '@/lib/types';
import { BUSY_DETAIL, NOTHING_COMPARED, REPORT } from '@/test/compare';
import { EVAL_A, EVAL_B, EVAL_BUSY } from '@/test/compare-runs';
import {
  compareFailure,
  compareHref,
  compareNotes,
  passAt1,
  pValue,
  sideLine,
  significanceLine,
  TASK_FILTERS,
  taskDelta,
  taskOrder,
  taskShown,
  taskState,
} from './compare';

const task = (key: string) => REPORT.tasks.find((item) => item.key === key) as CompareTask;
const keys = (tasks: CompareTask[]) => tasks.map((item) => item.key);

test('tasks that flipped come first: regressed, improved, mixed, then the ones that held, then not compared', () => {
  expect(keys(taskOrder(REPORT.tasks))).toEqual([
    'merge_intervals',
    'coin_change',
    'fizzbuzz',
    'climbing_stairs',
    'binary_search',
    'two_sum',
    'valid_parentheses',
    // Not compared, in the server's order.
    'group_anagrams',
    'house_robber',
    'matrix_spiral',
  ]);
});

test('mixed tasks are ordered by how far the solve rate fell', () => {
  const mixed = (key: string, delta: number): CompareTask => ({ ...task('fizzbuzz'), key, delta });
  expect(keys(taskOrder([mixed('up', 0.5), mixed('same', 0), mixed('down', -0.5)]))).toEqual([
    'down',
    'same',
    'up',
  ]);
});

test('each filter shows its own tasks, and flipped means regressed, improved or mixed', () => {
  const shown = Object.fromEntries(
    TASK_FILTERS.map((filter) => [filter, keys(REPORT.tasks.filter((item) => taskShown(item, filter)))]),
  );
  expect(shown.all).toHaveLength(10);
  expect(shown.flipped).toEqual(['coin_change', 'fizzbuzz', 'merge_intervals']);
  expect(shown.regressed).toEqual(['merge_intervals']);
  expect(shown.improved).toEqual(['coin_change']);
  expect(shown['not-compared']).toEqual(['group_anagrams', 'house_robber', 'matrix_spiral']);
  // The same rows the table lists first: a mixed task is one even when its rate ended where it began.
  expect(taskShown({ ...task('fizzbuzz'), delta: 0 }, 'flipped')).toBe(true);
  expect(taskShown(task('binary_search'), 'flipped')).toBe(false);
});

test('the compare address names the pair, the baseline alone, or neither', () => {
  expect(compareHref('eval a', 'eval b')).toBe('/runs/compare/?a=eval+a&b=eval+b');
  expect(compareHref('eval a')).toBe('/runs/compare/?a=eval+a');
  // With no eval named the page asks for the pair: no empty ?a= is left in the address.
  expect(compareHref()).toBe('/runs/compare/');
  expect(compareHref(null, '')).toBe('/runs/compare/');
});

test('a compared task says how it moved; one left out says why, never a flip', () => {
  expect(taskState(task('merge_intervals'))).toBe('regressed');
  expect(taskState(task('binary_search'))).toBe('both solved');
  expect(taskState(task('climbing_stairs'))).toBe('both failed');
  expect(taskState(task('group_anagrams'))).toBe('environment changed');
  expect(taskState(task('matrix_spiral'))).toBe('only in A');
  expect(taskState({ ...task('matrix_spiral'), status: 'only_b', a: null, b: task('matrix_spiral').a })).toBe(
    'only in B',
  );
  expect(taskState({ ...task('group_anagrams'), status: 'ambiguous' })).toBe('several environment versions');
  // Which side is not judged yet is named, since the report's own list does not say.
  expect(taskState(task('house_robber'))).toBe('not judged yet in B');
  expect(taskState(NOTHING_COMPARED.tasks[0])).toBe('not judged yet in A and B');
});

test('deltas are B minus A, in points for the solve rate and in score for the mean', () => {
  expect(taskDelta(task('merge_intervals'), 'rate')).toEqual({ change: '-100 pts', tone: 'bad' });
  expect(taskDelta(task('fizzbuzz'), 'rate')).toEqual({ change: '+50 pts', tone: 'good' });
  expect(taskDelta(task('binary_search'), 'rate')).toEqual({ change: 'no change', tone: 'neutral' });
  expect(taskDelta(task('merge_intervals'), 'score')).toEqual({ change: '-0.80', tone: 'bad' });
  // Float noise from the server (0.19999999999999996) reads as the score it is.
  expect(taskDelta(task('climbing_stairs'), 'score')).toEqual({ change: '+0.20', tone: 'good' });
});

test('a task that was not compared has no delta, even when both sides have a rate', () => {
  // The environment changed: A solved it and B did not, but that is not a regression.
  expect(taskDelta(task('group_anagrams'), 'rate')).toBeNull();
  expect(taskDelta(task('group_anagrams'), 'score')).toBeNull();
  expect(taskDelta(task('house_robber'), 'rate')).toBeNull();
  expect(taskDelta(task('matrix_spiral'), 'score')).toBeNull();
});

test('a side reads as solved of judged attempts; one with nothing judged has no rate, never 0 of 0', () => {
  expect(sideLine(task('fizzbuzz').a)).toBe('1 of 2');
  expect(sideLine(task('merge_intervals').b)).toBe('0 of 1');
  // Every attempt lacks a verdict: there is nothing to count.
  expect(sideLine(task('house_robber').b)).toBe('-');
  // The task did not run on this side.
  expect(sideLine(task('matrix_spiral').b)).toBe('-');
});

test('pass@1 is read for k = 1, and is missing when nothing was compared', () => {
  expect(passAt1(REPORT.a)).toBeCloseTo(0.643, 3);
  expect(passAt1(REPORT.b)).toBeCloseTo(0.714, 3);
  expect(passAt1(NOTHING_COMPARED.a)).toBeNull();
});

test('the paired test is put in plain words', () => {
  expect(significanceLine(REPORT.significance)).toBe('B better on 2, A better on 1, 4 ties');
  expect(significanceLine({ ...REPORT.significance, b_better: 0, ties: 1 })).toBe(
    'B better on 0, A better on 1, 1 tie',
  );
  expect(pValue(1)).toBe('p = 1');
  expect(pValue(0.0412)).toBe('p = 0.041');
  expect(pValue(0.625)).toBe('p = 0.63');
  expect(pValue(0.00002)).toBe('p < 0.001');
});

test('a note appears only for what the report left out, the changed environment first', () => {
  const notes = compareNotes(REPORT);
  expect(notes.map((note) => note.id)).toEqual(['changed', 'uncomparable', 'unverified', 'only_a']);
  expect(notes[0]).toEqual({
    id: 'changed',
    text: 'The environment changed between A and B for 1 task, which is left out of every rate',
    tasks: ['group_anagrams'],
  });
  expect(notes[1].text).toBe('1 task is not judged yet on a side, so it is left out of every rate');
  expect(notes[2].text).toBe(
    '1 task is compared without a check of the environment, since a run has no environment hash',
  );
  expect(notes[3].text).toBe('1 task ran only in A');

  const many = compareNotes({
    ...REPORT,
    changed: ['x', 'y'],
    ambiguous: ['z'],
    uncomparable: ['u', 'v'],
    unverified: ['s', 't'],
    only_b: ['p', 'q'],
  });
  expect(many.map((note) => note.id)).toEqual([
    'changed',
    'ambiguous',
    'uncomparable',
    'unverified',
    'only_a',
    'only_b',
  ]);
  expect(many[0].text).toBe(
    'The environment changed between A and B for 2 tasks, which are left out of every rate',
  );
  expect(many[1].text).toBe(
    '1 task ran on more than one version of the environment inside one eval, so it is left out of every rate',
  );
  expect(many[2].text).toBe('2 tasks are not judged yet on a side, so they are left out of every rate');
  expect(many[3].text).toBe(
    '2 tasks are compared without a check of the environment, since a run has no environment hash',
  );
  expect(many[5]).toEqual({ id: 'only_b', text: '2 tasks ran only in B', tasks: ['p', 'q'] });
  expect(compareNotes({ ...REPORT, changed: [], uncomparable: [], unverified: [], only_a: [] })).toEqual([]);
});

test('a comparison the server refused says which eval and what to do', () => {
  const evals = { a: EVAL_A, b: EVAL_BUSY };
  expect(compareFailure(`Run group ${EVAL_A} not found`, evals)).toEqual({
    kind: 'missing',
    text: `Eval A (${EVAL_A}) has no runs. Check the id or pick another eval.`,
  });
  expect(compareFailure(BUSY_DETAIL, evals)).toEqual({
    kind: 'running',
    text: `Eval B (${EVAL_BUSY}) is still running: 1 run is queued or running. Compare once it finishes.`,
  });
  expect(
    compareFailure(`Run group ${EVAL_A} has 12 runs queued or running; compare it once they finish`, evals)
      .text,
  ).toBe(`Eval A (${EVAL_A}) is still running: 12 runs are queued or running. Compare once it finishes.`);
  // An id with spaces, as a user may type it, is still named whole.
  expect(compareFailure('Run group my eval not found', { a: 'my eval', b: EVAL_B }).text).toBe(
    'Eval A (my eval) has no runs. Check the id or pick another eval.',
  );
});

test('any other failure is passed on as it came', () => {
  const evals = { a: EVAL_A, b: EVAL_B };
  expect(compareFailure('Internal Server Error', evals)).toEqual({
    kind: 'other',
    text: 'Could not compare: Internal Server Error',
  });
});
