/**
 * A made-up task set for the task set pages: their tests and screenshots. Every total is what the
 * server's own tally gives for the attempts below (src/deepgym/console/leaderboard.py), so the
 * rates, means and pass@k are real arithmetic over made-up attempts.
 */

import type {
  AttemptTotals,
  Leaderboard,
  LeaderboardRow,
  Solver,
  TaskSet,
  TaskSetPage,
  TaskSetSummary,
  TaskSetTasks,
  TaskStats,
} from '@/lib/types';

/** A solver with the id the server gives it: Python's `json.dumps` of its three fields. */
const solver = (kind: Solver['kind'], model: string | null = null): Solver => {
  const agent = kind === 'model' ? 'react-shell' : null;
  return { kind, agent, model, id: JSON.stringify([kind, agent, model]).replaceAll(',', ', ') };
};

const MODEL_A = solver('model', 'demo-model-a');
const MODEL_B = solver('model', 'demo-model-b');
/** Its two attempts both ended without a verdict, so it has nothing judged. */
const MODEL_C = solver('model', 'demo-model-c');
const REFERENCE = solver('reference');
const PASTED = solver('pasted');

export const TASKSET: TaskSet = {
  id: '7c2e9a41b0d3',
  name: 'Coding warm-up',
  description: 'Four short coding tasks and two multi-turn ones, run before a longer eval.',
  // api_request has attempts but none judged; valid_parentheses has no attempt at all.
  environments: [
    'coin_change',
    'two_sum',
    'merge_intervals',
    'file_manager',
    'api_request',
    'valid_parentheses',
  ],
  created_at: '2026-11-24T09:00:00Z',
  updated_at: '2026-12-01T16:00:00Z',
};

interface Attempt {
  solver: Solver;
  environment: string;
  /** The verifier's score; null when nothing judged the attempt. A score of 1 is a pass. */
  score: number | null;
  /** Steps of a traced attempt; a direct run has none. */
  steps?: number;
  /** Cost of a traced attempt in US dollars. The server does not send costs yet. */
  cost?: number;
  started_at: string;
}

let minute = 0;

/** One solver's attempts on one environment, a minute apart. */
const attempts = (
  who: Solver,
  environment: string,
  scores: (number | null)[],
  steps?: number[],
  costs?: number[],
): Attempt[] =>
  scores.map((score, index) => ({
    solver: who,
    environment,
    score,
    steps: steps?.[index],
    cost: costs?.[index],
    started_at: new Date(Date.UTC(2026, 11, 1, 10, minute++)).toISOString(),
  }));

const ATTEMPTS: Attempt[] = [
  ...attempts(REFERENCE, 'coin_change', [1]),
  ...attempts(REFERENCE, 'two_sum', [1]),
  ...attempts(REFERENCE, 'merge_intervals', [1]),
  ...attempts(REFERENCE, 'file_manager', [1]),
  ...attempts(MODEL_A, 'coin_change', [1, 1, 1], [6, 7, 5], [0.042, 0.047, 0.038]),
  ...attempts(MODEL_A, 'two_sum', [1, 1, 0.5], [4, 4, 9], [0.021, 0.02, 0.055]),
  // The sandbox died under the third attempt: it is counted, never scored.
  ...attempts(MODEL_A, 'merge_intervals', [1, 0.2, null], [8, 12, 3], [0.061, 0.083, 0.012]),
  ...attempts(MODEL_A, 'file_manager', [1], [4], [0.019]),
  ...attempts(MODEL_B, 'coin_change', [1, 0.6], [7, 11]),
  ...attempts(MODEL_B, 'two_sum', [1], [5]),
  ...attempts(MODEL_B, 'merge_intervals', [0.2, 0.4], [14, 13]),
  ...attempts(MODEL_C, 'api_request', [null, null], [5, 6]),
  ...attempts(PASTED, 'two_sum', [0.5]),
  ...attempts(PASTED, 'merge_intervals', [null]),
];

const mean = (values: number[]): number | null =>
  values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;

const defined = (values: (number | null | undefined)[]): number[] =>
  values.flatMap((value) => (value === null || value === undefined ? [] : [value]));

/** n choose k; 0 when k is more than n. */
function choose(n: number, k: number): number {
  if (k > n) return 0;
  let result = 1;
  for (let index = 1; index <= k; index++) result = (result * (n - k + index)) / index;
  return result;
}

const passes = (group: Attempt[]) => group.filter((attempt) => attempt.score === 1).length;

/** Totals as the server's `tally` computes them: means over the judged attempts, pass@k per environment then averaged. */
function tally(group: Attempt[]): AttemptTotals {
  const judged = group.filter((attempt) => attempt.score !== null);
  const perEnvironment = [...Map.groupBy(judged, (attempt) => attempt.environment).values()];
  const costs = defined(group.map((attempt) => attempt.cost));
  const no_verdict = group.length - judged.length;
  return {
    attempts: group.length,
    judged: judged.length,
    passed: passes(judged),
    mean_score: mean(defined(judged.map((attempt) => attempt.score))),
    mean_steps: mean(defined(group.map((attempt) => attempt.steps))),
    // Absent, as the server leaves it today, unless these attempts carry costs.
    ...(costs.length ? { mean_cost_usd: mean(costs) } : {}),
    pass_at: [1, 3, 5, 10].map((k) => {
      const estimates = perEnvironment.flatMap((mine) =>
        mine.length < k ? [] : [1 - choose(mine.length - passes(mine), k) / choose(mine.length, k)],
      );
      return { k, value: mean(estimates), environments: estimates.length };
    }),
    no_verdict,
    no_verdict_rate: group.length ? no_verdict / group.length : null,
  };
}

const on = (group: Attempt[], environment: string) =>
  group.filter((attempt) => attempt.environment === environment);

/** Rows as the server ranks them: best mean score first, those without one last. No two here tie. */
const ROWS: LeaderboardRow[] = [...Map.groupBy(ATTEMPTS, (attempt) => attempt.solver).entries()]
  .map(([who, mine]) => ({
    solver: who,
    totals: tally(mine),
    environments_covered: new Set(mine.map((attempt) => attempt.environment)).size,
    environments: TASKSET.environments.map((environment) => ({
      environment,
      totals: tally(on(mine, environment)),
    })),
  }))
  .toSorted(
    (a, b) =>
      (b.totals.mean_score ?? Number.NEGATIVE_INFINITY) - (a.totals.mean_score ?? Number.NEGATIVE_INFINITY),
  );

export const LEADERBOARD: Leaderboard = { rows: ROWS, unreadable_traces: 0 };

const TASK_STATS: TaskStats[] = TASKSET.environments.map((environment) => {
  const mine = on(ATTEMPTS, environment);
  const totals = tally(mine);
  const score_bins = Array.from({ length: 10 }, () => 0);
  for (const score of defined(mine.map((attempt) => attempt.score))) {
    score_bins[Math.min(Math.floor(score * 10), 9)] += 1;
  }
  return {
    environment,
    totals,
    score_bins,
    last_attempt_at:
      mine
        .map((attempt) => attempt.started_at)
        .toSorted()
        .at(-1) ?? null,
    pass_rate: totals.judged ? totals.passed / totals.judged : null,
  };
});

export const TASKS: TaskSetTasks = { environments: TASK_STATS, unreadable_traces: 0 };

/** The task set as the list shows it: its attempts and its best model (never a reference or pasted solution). */
const SUMMARY: TaskSetSummary = {
  ...TASKSET,
  attempts: ATTEMPTS.length,
  best_model: MODEL_A,
  best_mean_score: tally(ATTEMPTS.filter((attempt) => attempt.solver === MODEL_A)).mean_score,
};

/** Three attempts, none of them judged: the server names no best model and no score for it. */
const UNJUDGED: TaskSetSummary = {
  id: 'e15b7d2c9a40',
  name: 'Desktop apps',
  description: '',
  environments: ['expense_sheet', 'settings_tabs'],
  created_at: '2026-11-28T14:00:00Z',
  updated_at: '2026-11-28T14:00:00Z',
  attempts: 3,
  best_model: null,
  best_mean_score: null,
};

const TASKSETS: TaskSetPage = { tasksets: [SUMMARY, UNJUDGED], total: 2 };

/** The paths the task set pages request. */
export const PATHS = {
  list: '/api/tasksets?offset=0&limit=25',
  /** Every task set, which the list's headline adds up. */
  all: '/api/tasksets',
  taskset: `/api/tasksets/${TASKSET.id}`,
  tasks: `/api/tasksets/${TASKSET.id}/tasks`,
  leaderboard: `/api/tasksets/${TASKSET.id}/leaderboard`,
};

/**
 * Screenshot scene: the task set list, and the one task set's page with its Tasks and Leaderboard
 * tabs. The newest runs the list asks for are not task sets, and so are not here.
 */
export const scene = {
  [PATHS.list]: TASKSETS,
  [PATHS.all]: TASKSETS,
  [PATHS.taskset]: TASKSET,
  [PATHS.tasks]: TASKS,
  [PATHS.leaderboard]: LEADERBOARD,
} satisfies Record<string, TaskSetPage | TaskSet | TaskSetTasks | Leaderboard>;

/** A task set nothing has attempted, for a test that lists its own: `overrides` say what it is about. */
export const taskset = (id: string, overrides: Partial<TaskSetSummary> = {}): TaskSetSummary => ({
  id,
  name: `Set ${id}`,
  description: '',
  environments: ['echo', 'reverse'],
  created_at: '2026-10-20T10:00:00Z',
  updated_at: '2026-10-20T10:00:00Z',
  attempts: 0,
  best_model: null,
  best_mean_score: null,
  ...overrides,
});

/** What the list answers for `tasksets`: one page that holds them all. */
export const page = (tasksets: TaskSetSummary[]) =>
  Response.json({ tasksets, total: tasksets.length } satisfies TaskSetPage);
