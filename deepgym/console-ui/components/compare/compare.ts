/** Pure helpers behind the compare page: task order and filters, wording, notes, the case diff and why a comparison failed. */

import { formatCount, plural } from '@/lib/format';
import { type Delta, delta } from '@/lib/stats';
import type {
  CompareFlip,
  CompareReport,
  CompareSide,
  CompareSignificance,
  CompareTask,
  CompareTaskSide,
  RunDetail,
} from '@/lib/types';
import { caseName } from '@/lib/verdict';

/** The compare page for baseline `a` against `b`. Without one of them the page asks for it. */
export function compareHref(a?: string | null, b?: string | null): string {
  const query = new URLSearchParams({ ...(a && { a }), ...(b && { b }) }).toString();
  return query ? `/runs/compare/?${query}` : '/runs/compare/';
}

const FLIP_ORDER: Record<CompareFlip, number> = {
  regressed: 0,
  improved: 1,
  mixed: 2,
  both_failed: 3,
  both_solved: 4,
};
const NOT_COMPARED = 5;

/**
 * Tasks that need a look first: regressed, improved, mixed (the largest fall first), still
 * failed, still solved, then the ones that were not compared. The server's order is kept within each.
 */
export const taskOrder = (tasks: CompareTask[]): CompareTask[] =>
  tasks.toSorted(
    (x, y) =>
      (x.flip ? FLIP_ORDER[x.flip] : NOT_COMPARED) - (y.flip ? FLIP_ORDER[y.flip] : NOT_COMPARED) ||
      (x.delta ?? 0) - (y.delta ?? 0),
  );

/** The task filters, the first of them the one a page opens with: every task. */
export const TASK_FILTERS = ['all', 'flipped', 'regressed', 'improved', 'not-compared'] as const;
export type TaskFilter = (typeof TASK_FILTERS)[number];

const SHOWN: Record<TaskFilter, (task: CompareTask) => boolean> = {
  all: () => true,
  // The rows the table lists first: every compared task that did not stay solved or stay failed.
  flipped: (task) => task.flip === 'regressed' || task.flip === 'improved' || task.flip === 'mixed',
  regressed: (task) => task.flip === 'regressed',
  improved: (task) => task.flip === 'improved',
  'not-compared': (task) => task.status !== 'compared',
};

/** Whether `task` belongs under `filter`. */
export const taskShown = (task: CompareTask, filter: TaskFilter): boolean => SHOWN[filter](task);

const FLIP_WORDS: Record<CompareFlip, string> = {
  improved: 'improved',
  regressed: 'regressed',
  mixed: 'mixed',
  both_solved: 'both solved',
  both_failed: 'both failed',
};

/** How a compared task moved from A to B, or why a task was left out of the comparison. */
export function taskState(task: CompareTask): string {
  if (task.flip) return FLIP_WORDS[task.flip];
  switch (task.status) {
    case 'only_a':
      return 'only in A';
    case 'only_b':
      return 'only in B';
    case 'changed':
      return 'environment changed';
    case 'ambiguous':
      return 'several environment versions';
    case 'uncomparable': {
      // The report's list does not say which side is not judged yet; the attempts do. The API lists
      // no run that finished without a verdict, so such a side is one still running.
      const noneInA = !task.a?.attempts;
      const noneInB = !task.b?.attempts;
      if (noneInA && noneInB) return 'not judged yet in A and B';
      return noneInA ? 'not judged yet in A' : 'not judged yet in B';
    }
    default:
      return 'compared';
  }
}

/**
 * A compared task's change in solve rate or mean score, B minus A as the server computed it.
 * Null for a task that was not compared, even when both sides have a rate.
 */
export const taskDelta = (task: CompareTask, unit: 'rate' | 'score'): Delta | null =>
  delta(unit === 'rate' ? task.delta : task.score_delta, 0, unit, 'higher');

/** A side's solved count over its judged attempts; a dash when nothing was judged or the task did not run there. */
export const sideLine = (side: CompareTaskSide | null): string =>
  side?.attempts ? `${side.solved} of ${side.attempts}` : '-';

/** A side's pass@1 over the compared tasks, or null when no task was compared. */
export const passAt1 = (side: CompareSide): number | null => side.passk?.pass_at_k['1'] ?? null;

/** The paired test's task counts in plain words. */
export const significanceLine = (test: CompareSignificance): string =>
  `B better on ${formatCount(test.b_better)}, A better on ${formatCount(test.a_better)}, ${plural(test.ties, 'tie')}`;

/** A p-value to two digits where it matters: three decimals below 0.1, a floor of 0.001. */
export const pValue = (p: number): string =>
  p < 0.001 ? 'p < 0.001' : `p = ${Number(p.toFixed(p < 0.1 ? 3 : 2))}`;

interface CompareNote {
  id: 'changed' | 'ambiguous' | 'uncomparable' | 'unverified' | 'only_a' | 'only_b';
  /** A sentence without its full stop: the names of its tasks follow it, after a colon. */
  text: string;
  /** Every task the note is about. */
  tasks: string[];
}

/**
 * One note per kind of task the report left out or could not vouch for, only when there is one.
 * The changed environment comes first: it is the one that can pass for a regression.
 */
export function compareNotes(report: CompareReport): CompareNote[] {
  const note = (id: CompareNote['id'], text: (count: string, one: boolean) => string): CompareNote[] => {
    const tasks = report[id];
    const one = tasks.length === 1;
    return tasks.length ? [{ id, text: text(plural(tasks.length, 'task'), one), tasks }] : [];
  };
  const leftOut = (one: boolean) => `${one ? 'it is' : 'they are'} left out of every rate`;
  return [
    ...note(
      'changed',
      (count, one) =>
        `The environment changed between A and B for ${count}, which ${one ? 'is' : 'are'} left out of every rate`,
    ),
    ...note(
      'ambiguous',
      (count, one) =>
        `${count} ran on more than one version of the environment inside one eval, so ${leftOut(one)}`,
    ),
    ...note(
      'uncomparable',
      (count, one) => `${count} ${one ? 'is' : 'are'} not judged yet on a side, so ${leftOut(one)}`,
    ),
    ...note(
      'unverified',
      (count, one) =>
        `${count} ${one ? 'is' : 'are'} compared without a check of the environment, since a run has no environment hash`,
    ),
    ...note('only_a', (count) => `${count} ran only in A`),
    ...note('only_b', (count) => `${count} ran only in B`),
  ];
}

/** A case's verdict on one side: absent when that run does not list it. */
export type CaseVerdict = 'pass' | 'fail' | 'not judged yet' | 'absent';
type CaseChange = 'now fails' | 'now passes' | 'only in A' | 'only in B' | 'not judged' | 'same';

export interface CaseDiff {
  id: string;
  a: CaseVerdict;
  b: CaseVerdict;
  change: CaseChange;
}

const CHANGE_ORDER: Record<CaseChange, number> = {
  'now fails': 0,
  'now passes': 1,
  'only in A': 2,
  'only in B': 3,
  'not judged': 4,
  same: 5,
};

/**
 * A run's cases by name. An unnamed case is known by its place, as the cases table names it, so
 * two runs pair their unnamed cases in order; a repeated name gets a count, so none is dropped.
 */
function casesByName(run: RunDetail): Map<string, boolean> {
  const cases = new Map<string, boolean>();
  for (const [index, item] of (run.result?.cases ?? []).entries()) {
    const base = caseName(item, index);
    let name = base;
    for (let copy = 2; cases.has(name); copy += 1) name = `${base} (${copy})`;
    cases.set(name, item.passed);
  }
  return cases;
}

function caseChange(a: CaseVerdict, b: CaseVerdict): CaseChange {
  if (a === 'not judged yet' || b === 'not judged yet') return 'not judged';
  if (a === 'absent') return 'only in B';
  if (b === 'absent') return 'only in A';
  if (a === b) return 'same';
  return b === 'pass' ? 'now passes' : 'now fails';
}

/**
 * The cases of run `a` and run `b` side by side, paired by name, the ones that changed first.
 * A run not judged yet judged none of its cases: whatever placeholder pass or fail the run or its
 * result keeps, each case reads "not judged yet" on that side, never fail. The server's
 * `has_verdict` decides: null while a run is queued or running. The API lists no run that
 * finished without a verdict.
 */
export function diffCases(a: RunDetail, b: RunDetail): CaseDiff[] {
  const [casesA, casesB] = [casesByName(a), casesByName(b)];
  const verdict = (run: RunDetail, cases: Map<string, boolean>, id: string): CaseVerdict => {
    if (!run.has_verdict) return 'not judged yet';
    const passed = cases.get(id);
    return passed === undefined ? 'absent' : passed ? 'pass' : 'fail';
  };
  return [...new Set([...casesA.keys(), ...casesB.keys()])]
    .map((id): CaseDiff => {
      const [inA, inB] = [verdict(a, casesA, id), verdict(b, casesB, id)];
      return { id, a: inA, b: inB, change: caseChange(inA, inB) };
    })
    .toSorted((x, y) => CHANGE_ORDER[x.change] - CHANGE_ORDER[y.change]);
}

interface CompareFailure {
  /** missing: an eval has no runs; running: an eval has not finished. */
  kind: 'missing' | 'running' | 'other';
  text: string;
}

// A known limit: the shared API layer drops the HTTP status (404, 409, 422), so these match the
// server's wording instead. A reworded server message falls through to "other", which still shows
// it whole. Switch to the status once lib/api.ts carries it. The page always sends a and b alone,
// so the server's 422 for a missing, unknown or repeated parameter has no case of its own.
const NOT_FOUND = /^Run group (.+) not found$/;
const STILL_RUNNING = /^Run group (.+) has (\d+) runs queued or running/;

/** Why the server would not compare `evals`, and what to do about it. */
export function compareFailure(message: string, evals: { a: string; b: string }): CompareFailure {
  const side = (id: string) => (id === evals.a ? `A (${id})` : id === evals.b ? `B (${id})` : id);
  const missing = NOT_FOUND.exec(message);
  if (missing) {
    return {
      kind: 'missing',
      text: `Eval ${side(missing[1])} has no runs. Check the id or pick another eval.`,
    };
  }
  const running = STILL_RUNNING.exec(message);
  if (running) {
    const busy = running[2] === '1' ? '1 run is' : `${running[2]} runs are`;
    return {
      kind: 'running',
      text: `Eval ${side(running[1])} is still running: ${busy} queued or running. Compare once it finishes.`,
    };
  }
  return { kind: 'other', text: `Could not compare: ${message}` };
}
