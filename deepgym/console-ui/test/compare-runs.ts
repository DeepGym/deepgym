/**
 * The made-up evals of the compare page's tests and screenshots, and every run of the two that are
 * compared. `test/compare.ts` holds the report the library's own `compare()` returns for these runs.
 */

import type { CaseResult, RunDetail, RunGroup, RunPage, RunSummary } from '@/lib/types';

/** The baseline eval and the one compared against it. */
export const EVAL_A = '4b8e0c61d2f7';
export const EVAL_B = '9f1c2d7ab34e';
/** An eval that still has a run queued, so the server refuses to compare it. */
export const EVAL_BUSY = '2d6a91f0c8e3';
/** Two evals whose only run died in the sandbox: nothing was judged on either side. */
export const EVAL_DEAD_A = 'c07d3e9a1b52';
export const EVAL_DEAD_B = 'e4a6f8b0d913';

const aCase = (id: string, passed: boolean, error: string | null = null): CaseResult => ({
  id,
  passed,
  score: passed ? 1 : 0,
  input_summary: id,
  expected_summary: '',
  actual_summary: '',
  error,
  execution_time_ms: 2,
});

const MERGE_CASES = ['empty list', 'one interval', 'touching ends', 'nested intervals', 'unsorted input'];
/** The cases B's merge_intervals run broke. */
const BROKEN = new Set(['touching ends', 'unsorted input']);

interface Outcome {
  score: number | null;
  passed: boolean | null;
  /** Set on a run nothing judged. */
  error_type?: string;
  cases?: CaseResult[];
  /** The environment hash differs from the one every other run used. */
  rebuilt?: boolean;
  /** A run stored before the hash was kept. */
  unhashed?: boolean;
}

const PASS: Outcome = { score: 1, passed: true };
const fail = (score: number): Outcome => ({ score, passed: false });

/** Each eval's runs, in the order they were queued; an environment listed twice ran twice. */
const PLAN: Record<string, [environment: string, outcome: Outcome][]> = {
  [EVAL_A]: [
    ['binary_search', PASS],
    ['climbing_stairs', fail(0.4)],
    ['coin_change', fail(0.25)],
    ['fizzbuzz', PASS],
    ['fizzbuzz', fail(0.5)],
    ['group_anagrams', PASS],
    ['house_robber', PASS],
    ['matrix_spiral', PASS],
    ['merge_intervals', { ...PASS, cases: MERGE_CASES.map((id) => aCase(id, true)) }],
    ['two_sum', PASS],
    ['valid_parentheses', { ...PASS, unhashed: true }],
  ],
  [EVAL_B]: [
    ['binary_search', PASS],
    ['climbing_stairs', fail(0.6)],
    ['coin_change', PASS],
    ['fizzbuzz', PASS],
    ['fizzbuzz', PASS],
    ['group_anagrams', { ...fail(0.3), rebuilt: true }],
    ['house_robber', { score: null, passed: null, error_type: 'sandbox_error' }],
    [
      'merge_intervals',
      {
        ...fail(0.2),
        cases: MERGE_CASES.map((id) =>
          aCase(id, !BROKEN.has(id), BROKEN.has(id) ? 'expected [[1, 5]], got [[1, 3], [3, 5]]' : null),
        ),
      },
    ],
    ['two_sum', PASS],
    ['two_sum', { score: null, passed: null, error_type: 'verifier_error' }],
    ['valid_parentheses', PASS],
  ],
};

/**
 * Run ids are 12 hex characters, as the server makes them: eight per eval, with the run's place in
 * it after the first four. A row shows the first eight of an id, so no two runs may share them.
 */
const ID_PARTS: Record<string, [start: string, end: string]> = {
  [EVAL_A]: ['5e21', 'a7c0'],
  [EVAL_B]: ['b3d9', 'f04e'],
};

/**
 * A stand-in for an environment's sha256, one per environment and build. A rebuilt environment
 * differs from its first characters on, as a real hash would.
 */
const hash = (environment: string, rebuilt = false) => {
  const bytes = [...environment].map((char) => char.charCodeAt(0).toString(16));
  return (rebuilt ? bytes.toReversed() : bytes).join('').padEnd(64, '3a');
};

function detail(group_id: string, index: number, environment: string, outcome: Outcome): RunDetail {
  const judged = outcome.passed !== null;
  // A sandbox failure leaves no result; a verifier failure leaves its placeholder 0 and fail.
  const raised = outcome.error_type === 'sandbox_error';
  const [start, end] = ID_PARTS[group_id];
  return {
    id: `${start}${index.toString(16).padStart(4, '0')}${end}`,
    group_id,
    environment,
    mode: 'local',
    provider: 'local',
    reference: false,
    status: raised ? 'failed' : 'completed',
    score: outcome.score,
    passed: outcome.passed,
    has_verdict: judged,
    error_type: outcome.error_type ?? null,
    duration_ms: 840 + index * 35,
    created_at: group_id === EVAL_A ? '2026-11-30T09:12:00Z' : '2026-12-01T16:40:00Z',
    finished_at: group_id === EVAL_A ? '2026-11-30T09:12:04Z' : '2026-12-01T16:40:05Z',
    environment_sha256: outcome.unhashed ? null : hash(environment, outcome.rebuilt),
    solution: 'def solve(*args):\n    ...\n',
    error: raised ? 'SandboxError: the sandbox exited before the verifier ran' : null,
    result: raised
      ? null
      : {
          score: outcome.score ?? 0,
          passed: outcome.passed ?? false,
          output: '',
          stderr: judged ? '' : 'verifier printed no JSON',
          exit_code: judged ? (outcome.passed ? 0 : 1) : 2,
          execution_time_ms: 12,
          sandbox_id: 'local',
          reward_components: null,
          metrics: null,
          seed: null,
          truncated: false,
          error_type: outcome.error_type ?? null,
          cases: outcome.cases ?? null,
          isolation: 'none',
          has_verdict: judged,
        },
  };
}

/** Every run of both evals, with its result. */
export const RUNS: RunDetail[] = Object.entries(PLAN).flatMap(([group_id, plan]) =>
  plan.map(([environment, outcome], index) => detail(group_id, index, environment, outcome)),
);

const summary = ({ solution: _solution, error: _error, result: _result, ...run }: RunDetail): RunSummary =>
  run;

/** The runs of `group_id` on `environment`, as the run list answers. */
export function runsPage(group_id: string, environment: string): RunPage {
  const runs = RUNS.filter((run) => run.group_id === group_id && run.environment === environment).map(
    summary,
  );
  return { runs, total: runs.length };
}

/** Both evals as the list of evals answers: each one's runs counted, the newest eval first. */
export const GROUPS: RunGroup[] = [...Map.groupBy(RUNS, (run) => run.group_id)]
  .map(([group_id, runs]) => ({
    group_id,
    created_at: runs.map((run) => run.created_at).toSorted()[0],
    run_count: runs.length,
    environments: [...new Set(runs.map((run) => run.environment))].toSorted(),
  }))
  .toSorted((one, other) => other.created_at.localeCompare(one.created_at));

/** The path the page requests for one side's runs of one task. */
export const runsPath = (group_id: string, environment: string): string =>
  `/api/runs?group_id=${group_id}&environment=${environment}`;
