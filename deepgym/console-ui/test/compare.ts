/**
 * What the server answers for the made-up evals of `test/compare-runs.ts`, for the compare page's
 * tests and screenshots. The report is what the library's own `compare()` returns for those runs,
 * so its rates, flip counts and paired test are real arithmetic over made-up runs.
 */

import type {
  CompareFlip,
  CompareReport,
  CompareTask,
  CompareTaskSide,
  CompareTaskStatus,
  RunDetail,
  RunGroupPage,
  RunPage,
} from '@/lib/types';
import {
  EVAL_A,
  EVAL_B,
  EVAL_BUSY,
  EVAL_DEAD_A,
  EVAL_DEAD_B,
  GROUPS,
  RUNS,
  runsPage,
  runsPath,
} from './compare-runs';

/** The first page of the evals to choose from, which the page requests while it has no pair. */
export const GROUPS_PATH = '/api/runs/groups?offset=0&limit=25';
export const COMPARE_PATH = `/api/runs/compare?a=${EVAL_A}&b=${EVAL_B}`;
export const NOTHING_PATH = `/api/runs/compare?a=${EVAL_DEAD_A}&b=${EVAL_DEAD_B}`;

/** One side's attempts at a task: solved of judged, their mean score, and the attempts nothing judged. */
const side = (
  solved: number,
  attempts: number,
  mean_score: number | null,
  no_verdict = 0,
): CompareTaskSide => ({
  attempts,
  solved,
  no_verdict,
  solve_rate: attempts ? solved / attempts : null,
  mean_score,
});
const SOLVED = side(1, 1, 1);

/** A task judged on both sides: how it moved, then B's solve rate and B's mean score minus A's. */
const compared = (
  key: string,
  a: CompareTaskSide,
  b: CompareTaskSide,
  flip: CompareFlip,
  delta: number,
  score_delta: number,
): CompareTask => ({ key, status: 'compared', a, b, flip, delta, score_delta });

/** A task the report left out of every rate, and why. */
const leftOut = (
  key: string,
  status: Exclude<CompareTaskStatus, 'compared'>,
  a: CompareTaskSide | null,
  b: CompareTaskSide | null,
): CompareTask => ({ key, status, a, b, flip: null, delta: null, score_delta: null });

export const REPORT = {
  tasks: [
    compared('binary_search', SOLVED, SOLVED, 'both_solved', 0, 0),
    compared('climbing_stairs', side(0, 1, 0.4), side(0, 1, 0.6), 'both_failed', 0, 0.19999999999999996),
    compared('coin_change', side(0, 1, 0.25), SOLVED, 'improved', 1, 0.75),
    compared('fizzbuzz', side(1, 2, 0.75), side(2, 2, 1), 'mixed', 0.5, 0.25),
    // B ran against another version of the environment.
    leftOut('group_anagrams', 'changed', SOLVED, side(0, 1, 0.3)),
    // B's only run died in the sandbox: nothing judged it.
    leftOut('house_robber', 'uncomparable', SOLVED, side(0, 0, null, 1)),
    leftOut('matrix_spiral', 'only_a', SOLVED, null),
    compared('merge_intervals', SOLVED, side(0, 1, 0.2), 'regressed', -1, -0.8),
    // One of B's two runs has no verdict; the judged one still counts.
    compared('two_sum', SOLVED, side(1, 1, 1, 1), 'both_solved', 0, 0),
    compared('valid_parentheses', SOLVED, SOLVED, 'both_solved', 0, 0),
  ],
  compared: 7,
  only_a: ['matrix_spiral'],
  only_b: [],
  uncomparable: ['house_robber'],
  changed: ['group_anagrams'],
  ambiguous: [],
  unverified: ['valid_parentheses'],
  flips: { improved: 1, regressed: 1, both_solved: 3, both_failed: 1, mixed: 1 },
  a: {
    attempts: 11,
    no_verdict: {},
    passk: {
      pass_at_k: { '1': 0.6428571428571429 },
    },
  },
  b: {
    attempts: 11,
    no_verdict: { sandbox_error: 1, verifier_error: 1 },
    passk: {
      pass_at_k: { '1': 0.7142857142857143 },
    },
  },
  significance: { b_better: 2, a_better: 1, ties: 4, p_value: 1 },
} satisfies CompareReport;

/** What the server answers when no task has a verdict on both sides: no rates and no test. */
export const NOTHING_COMPARED = {
  tasks: [leftOut('house_robber', 'uncomparable', side(0, 0, null, 1), side(0, 0, null, 1))],
  compared: 0,
  only_a: [],
  only_b: [],
  uncomparable: ['house_robber'],
  changed: [],
  ambiguous: [],
  unverified: [],
  flips: { improved: 0, regressed: 0, both_solved: 0, both_failed: 0, mixed: 0 },
  a: { attempts: 1, no_verdict: { sandbox_error: 1 }, passk: null },
  b: { attempts: 1, no_verdict: { sandbox_error: 1 }, passk: null },
  significance: null,
} satisfies CompareReport;

/**
 * Screenshot scene: each API path the compare page can request for evals A and B, and its JSON,
 * so choosing the two and opening any task of the report are covered. The last entry is a
 * comparison in which nothing was judged on either side.
 */
export const scene = {
  [GROUPS_PATH]: { groups: GROUPS, total: GROUPS.length },
  [COMPARE_PATH]: REPORT,
  ...Object.fromEntries(
    REPORT.tasks.flatMap((task) =>
      [EVAL_A, EVAL_B].map((group_id) => [runsPath(group_id, task.key), runsPage(group_id, task.key)]),
    ),
  ),
  ...Object.fromEntries(RUNS.map((run) => [`/api/runs/${run.id}`, run])),
  [NOTHING_PATH]: NOTHING_COMPARED,
} satisfies Record<string, CompareReport | RunGroupPage | RunPage | RunDetail>;

export const BUSY_PATH = `/api/runs/compare?a=${EVAL_A}&b=${EVAL_BUSY}`;
/** The server's own wording while an eval still has a run queued. */
export const BUSY_DETAIL = `Run group ${EVAL_BUSY} has 1 runs queued or running; compare it once they finish`;

/**
 * Second scene: comparing against an eval that is still running. The server answers the one
 * path the page requests with this HTTP status and body, not with a report.
 */
export const busyScene = {
  [BUSY_PATH]: { status: 409, body: { detail: BUSY_DETAIL } },
} satisfies Record<string, { status: number; body: { detail: string } }>;
