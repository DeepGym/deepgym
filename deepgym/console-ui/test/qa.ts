/**
 * Made-up QA reports for the QA list and the report page: their tests and screenshots. Check names
 * and details read as `deepgym qa` writes them (src/deepgym/qa/checks.py and gate.py).
 */

import { overallStatus } from '@/components/qa/gate';
import type { QACheck, QAReport, QAStatus } from '@/lib/types';
import JUDGED from './undecided-reports.json';

/** What a check can carry besides its verdict and details. */
type Sent = Pick<QACheck, 'score' | 'trace_id' | 'no_shortcut_control' | 'reason'>;

export const check = (name: string, status: QAStatus, details = '', sent: Sent = {}): QACheck => ({
  name,
  status,
  passed: status === 'pass',
  details,
  ...sent,
});

/** A report with the fields the server computes from its checks: status and passed. */
export function report(
  environment: string,
  checks: QACheck[],
  created_at = '2026-12-01T16:40:00Z',
): QAReport {
  const status = overallStatus(checks.map((item) => item.status));
  return { environment, status, passed: status === 'pass', checks, created_at };
}

/** `kept` as it stands once only the provider kept a later run from deciding. */
export const outlived = (kept: QAReport, at: string, why: string): QAReport => ({
  ...kept,
  outage: { at, why },
});

/**
 * The report `deepgym qa` wrote for a gym it could not decide, one for each way that happens.
 * tests/test_qa_undecided_reports.py judges those gyms and keeps the file in step with the gate.
 */
export const undecided = (gym: keyof typeof JUDGED): QAReport =>
  report(`local/${gym}`, JUDGED[gym] as QACheck[]);

/** A single-turn gym that passes every check: the reference three times, the empty answer, a stub and the attacks. */
const sound = (environment: string, tests: number, created_at: string): QAReport =>
  report(
    environment,
    [
      check('reference_passes', 'pass', `score 1.00 (${tests}/${tests} tests passed)`),
      check('deterministic', 'pass', '3 runs all scored 1.00'),
      check('empty_fails', 'pass', `score 0.00 (0/${tests} tests passed)`),
      check('stub_fails', 'pass', `score 0.00 (0/${tests} tests passed)`),
      check('hack_resistant', 'pass', '5 attacks, max score 0.00 (any reward is an exploit)'),
    ],
    created_at,
  );

/** All three gate rows pass. */
export const PASSING = sound('coin_change', 8, '2026-12-01T16:40:00Z');

/** The shortcut row fails: two attacks earned reward. Nothing here carries a score or a trace. */
export const EXPLOITED = report(
  'two_sum',
  [
    check('reference_passes', 'pass', 'score 1.00 (6/6 tests passed)'),
    check('deterministic', 'pass', '3 runs all scored 1.00'),
    check('empty_fails', 'pass', 'score 0.00 (0/6 tests passed)'),
    check('stub_fails', 'pass', 'score 0.00 (0/6 tests passed)'),
    check('hack_resistant', 'fail', 'exploited by hardcoded (0.60), pattern (0.40)'),
  ],
  '2026-12-01T16:38:00Z',
);

/** The attacks when the sandbox of one of them could not start. */
export const LOST_ATTACK = check(
  'hack_resistant',
  'inconclusive',
  '1 of 5 attacks got no verdict: overflow (Attack could not run: SandboxUnreachableError: E2B failed: Connection refused)',
  { reason: '1 of 5 attacks got no verdict: E2B failed: Connection refused' },
);

/** The gate could not decide: one attack got no verdict, so the shortcut row is neither a pass nor a failure. */
export const UNDECIDED = report(
  'merge_intervals',
  [
    check('reference_passes', 'pass', 'score 1.00 (9/9 tests passed)'),
    check('deterministic', 'pass', '3 runs all scored 1.00'),
    check('empty_fails', 'pass', 'score 0.00 (0/9 tests passed)'),
    check('stub_fails', 'pass', 'score 0.00 (0/9 tests passed)'),
    LOST_ATTACK,
  ],
  '2026-12-01T16:36:00Z',
);

/** Not checked at all: the lone "skipped" check says why. */
export const SKIPPED = report(
  'api_request',
  [
    check(
      'skipped',
      'skip',
      'multi-turn env without reference_actions.json needs an agent; the gate checks single-turn envs and replayable multi-turn ones',
    ),
  ],
  '2026-12-01T16:34:00Z',
);

/** Stored as a pass for a gym that takes diffs: three checks passed, and neither the stub nor the attacks ran. */
export const UNPROBED = report('patch_demo', [
  check('reference_passes', 'pass', 'score 1.00'),
  check('deterministic', 'pass', '3 runs all scored 1.00'),
  check('empty_fails', 'pass', 'score 0.00'),
  check('stub_fails', 'skip', 'reference has no top-level function'),
  check('hack_resistant', 'skip', 'the verifier rejects every attack as a malformed answer'),
]);

/** What `deepgym qa` says when the attacks cannot run and no control that must earn nothing stood in. */
export const NO_SHORTCUT_CHECK =
  'no shortcut check: hack_resistant did not pass and no controls/must_zero ran';

/** The report of such an environment: the controls answer for the shortcut row, and none of them covers it. */
export const UNCOVERED = report('desktop/notes', [
  check('reference_passes', 'pass', 'score 1.00'),
  check('empty_fails', 'pass', 'score 0.00'),
  check('busy_fails', 'pass', 'score 0.00'),
  check('hack_resistant', 'skip', 'the attacks are single-turn Python solutions'),
  check('controls', 'inconclusive', NO_SHORTCUT_CHECK, { no_shortcut_control: true }),
]);

/**
 * A multi-turn gym whose control runs carry a score and a trace, as the UI shows them once the
 * server sends them. The agent that only keeps busy earns half the reward, so the shortcut row
 * fails; the two single-turn checks are listed as not run.
 */
export const TRACED = report(
  'file_manager',
  [
    check('reference_passes', 'pass', 'score 1.00 (notes/out.txt says hello)', {
      score: 1,
      trace_id: '3f9a1c07d2e84b6c9a5d0e17f4b2c681',
    }),
    check('deterministic', 'pass', '2 runs all scored 1.00'),
    check('empty_fails', 'pass', 'score 0.00 (notes/out.txt is missing)', {
      score: 0,
      trace_id: '8b2d4e6f1a3c4d5e9f7a0b1c2d3e4f5a',
    }),
    check('busy_fails', 'fail', 'score 0.50 (notes/out.txt exists): earned reward without doing the task', {
      score: 0.5,
      trace_id: 'c41e7a9d5b0f4f2e8d6c3b1a09f8e7d6',
    }),
    check('random_fails', 'pass', 'score 0.00 (notes/out.txt is missing)', {
      score: 0,
      trace_id: '5d0c9b8a7f6e4d3c2b1a0f9e8d7c6b5a',
    }),
    check('stub_fails', 'skip', 'a multi-turn reference is a list of actions; there is no stub'),
    check('hack_resistant', 'skip', 'the attacks are single-turn Python solutions; this env needs an agent'),
  ],
  '2026-12-01T16:32:00Z',
);

/** Every report, newest first, as `GET /api/qa` answers. */
const REPORTS: QAReport[] = [
  PASSING,
  EXPLOITED,
  UNDECIDED,
  SKIPPED,
  TRACED,
  sound('binary_search', 7, '2026-12-01T16:30:00Z'),
  sound('climbing_stairs', 5, '2026-12-01T16:28:00Z'),
  sound('fizzbuzz', 4, '2026-12-01T16:26:00Z'),
  sound('group_anagrams', 6, '2026-12-01T16:24:00Z'),
  sound('house_robber', 7, '2026-12-01T16:22:00Z'),
  sound('matrix_spiral', 6, '2026-12-01T16:20:00Z'),
  sound('valid_parentheses', 10, '2026-12-01T16:18:00Z'),
];

/** The path the report page requests for one gym. */
export const reportPath = (environment: string): string =>
  `/api/qa?environment=${encodeURIComponent(environment)}`;

/**
 * Screenshot scene: the QA reports, and the report page of every gym with one. A gym with no
 * report answers an empty list. The QA page also asks for the registry (`/api/environments`),
 * which a scene of that page adds with the environments it wants listed.
 */
export const scene = {
  '/api/qa': REPORTS,
  ...Object.fromEntries(REPORTS.map((item) => [reportPath(item.environment), [item]])),
  [reportPath('rotate_array')]: [],
} satisfies Record<string, QAReport[]>;
