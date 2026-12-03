/**
 * The sample build whose gate could not decide because nothing independent of the agent's own
 * controls covered what the gym delivers.
 */

import type { BuildDetail, RawEvent } from '@/components/builds/types';
import { ACCOUNT_FILES } from './account-files';
import { called, returned, said } from './events';
import { check, gateReport, qaOutput } from './gate';
import { delivered, listed } from './gym';

const ONE_INCONCLUSIVE = '0 passed, 0 failed, 1 inconclusive, 0 skipped';

const BOOKS = '/home/demo/books/deepgym-build-m6c0yr3j';

/** The gate's line for a gym whose output no independent wrong answer was tried against. */
const UNCOVERED_REPORT =
  'No independent wrong-artifact check covered report.json. Please review verifier.py and add ' +
  'discriminating must_zero controls before approving.';

const NO_STUB = 'a multi-turn reference is a list of actions; there is no stub';
const NO_ATTACKS = 'the attacks are single-turn Python solutions; this env needs an agent';
const BOOKS_CONTROLS =
  '0 must_pass and 1 must_fail and 1 must_zero controls, 4 runs each: every run as stated ' +
  '(must_fail/deepgym_baseline scored 0; must_zero/all_in_rent.json scored 0)';

const BOOKS_DONE =
  'Every check that ran passes, and QA is still inconclusive: nothing independent of my own control ' +
  'shows that the verifier turns down a wrong report.json. I cannot settle that from inside the build, ' +
  'so verifier.py needs a review before anyone approves the gym.';

const BOOKS_SESSION: RawEvent[] = [
  { type: 'system', subtype: 'init', session_id: 'sample-session-3', model: 'claude-opus-5-5', cwd: BOOKS },
  said(
    'The export holds the ledger rows of the quarter, the checklist step that asked for a total per ' +
      'account, and the report the bookkeeper filed two days later. That is a dated request with a later ' +
      'answer, so I will build a multi-turn gym in which the solver writes report.json.',
  ),
  called('b1', 'Write', { file_path: `${BOOKS}/SOURCE.md`, content: ACCOUNT_FILES['SOURCE.md'] }),
  returned('b1', `File created successfully at: ${BOOKS}/SOURCE.md`),
  called('b2', 'Write', {
    file_path: `${BOOKS}/envs/account_totals/verifier.py`,
    content: ACCOUNT_FILES['envs/account_totals/verifier.py'],
  }),
  returned('b2', `File created successfully at: ${BOOKS}/envs/account_totals/verifier.py`),
  called('b3', 'Write', {
    file_path: `${BOOKS}/envs/account_totals/controls/must_zero/all_in_rent.json`,
    content: ACCOUNT_FILES['envs/account_totals/controls/must_zero/all_in_rent.json'],
  }),
  returned(
    'b3',
    `File created successfully at: ${BOOKS}/envs/account_totals/controls/must_zero/all_in_rent.json`,
  ),
  called('b4', 'Bash', { command: 'deepgym qa envs/account_totals --mode docker' }),
  returned(
    'b4',
    qaOutput(
      'account_totals',
      'ok - ok ok skip ok ok skip ok - - INCONCLUSIVE',
      [
        `stub_fails: not run: ${NO_STUB}`,
        `hack_resistant: not run: ${NO_ATTACKS}`,
        `controls: ${BOOKS_CONTROLS}`,
        `wrong_artifact_coverage: ${UNCOVERED_REPORT}`,
      ],
      ONE_INCONCLUSIVE,
    ),
    true,
  ),
  said(BOOKS_DONE),
  {
    type: 'result',
    subtype: 'success',
    is_error: false,
    num_turns: 6,
    duration_ms: 241_000,
    total_cost_usd: 1.07,
    usage: {
      input_tokens: 52,
      output_tokens: 8_960,
      cache_read_input_tokens: 742_000,
      cache_creation_input_tokens: 76_000,
    },
    result: BOOKS_DONE,
  },
];

/**
 * Gate inconclusive (exit 3): every check that ran passed, and nothing independent of the agent's
 * own controls covers the data file the gym delivers, so a person has to review the verifier.
 */
export const UNCOVERED: BuildDetail = {
  id: 'd3a95c710e6f4a8cb2d7f1e9a4c6b035',
  source: '/home/demo/books/exports/2026-q3',
  agent: 'claude',
  headless: true,
  status: 'gate_inconclusive',
  gym: 'account_totals',
  started_at: '2026-12-02T10:21:15Z',
  finished_at: '2026-12-02T10:25:43Z',
  command: 'deepgym build /home/demo/books/exports/2026-q3 --agent claude --headless --mode docker',
  workspace: BOOKS,
  ...delivered(`${BOOKS}-gym-hmxwxhov/envs/account_totals`),
  exit_code: 3,
  error: null,
  session: { trace_id: 'c1e4a7f03b6d49e2a5f8c0d3b6e9a214', events: BOOKS_SESSION },
  files: listed(ACCOUNT_FILES),
  gate: gateReport(
    'inconclusive',
    [
      check('reference_passes', 'pass', 'score 1.00 (2/2 cases passed)', 1),
      check('deterministic', 'pass', '4 runs all scored 1.00'),
      check('empty_fails', 'pass', 'score 0.00 (1/2 cases passed)', 0),
      check('busy_fails', 'pass', 'score 0.00 (1/2 cases passed)', 0),
      check('random_fails', 'pass', 'score 0.00 (1/2 cases passed)', 0),
      check('stub_fails', 'skip', NO_STUB),
      check('hack_resistant', 'skip', NO_ATTACKS),
      check('controls', 'pass', BOOKS_CONTROLS),
      check('wrong_artifact_coverage', 'inconclusive', UNCOVERED_REPORT),
    ],
    {
      mode: 'docker',
      checked_at: '2026-12-02T10:25:43Z',
      environment_sha256: '2b7d90e4a1c68f35d9e2b6a0c4f81735e6a9d2c5f8b1e4a7d0c3f6b92e5a8d1c',
    },
  ),
};
