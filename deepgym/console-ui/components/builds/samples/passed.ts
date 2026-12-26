/** The sample build whose gate passed, with the Claude Code session that got it there. */

import type { BuildDetail, RawEvent } from '@/components/builds/types';
import { called, FUNCTION_EXAMPLE, git, returned, said, scaffolded } from './events';
import { check, controlsAsStated, functionChecks, gateReport, QA_FAILED_SHORT, qaOutput } from './gate';
import { delivered, listed } from './gym';
import { ALL_OR_NOTHING, INVOICE_FILES, PER_CASE } from './invoice-files';

const ONE_PASSED = '1 passed, 0 failed, 0 inconclusive, 0 skipped';

const LEDGER_CONTROLS = controlsAsStated('float_sum.py');

const GIT = git('/tmp/deepgym-history-w3n8qk2c');

// A build makes its workspace in the folder the command ran in, never inside the source, and the
// gate checks a copy of the gym in a folder beside it.
const LEDGER = '/home/demo/deepgym-build-k3x9qz7a';

const LEDGER_DONE =
  'QA passes. The reference earns 1.00 on every run, and the empty answer and the float sum shortcut ' +
  'each earn 0.00 with a verdict. The gym is in envs/invoice_total and the evidence is in SOURCE.md.';

const CLAUDE_SESSION: RawEvent[] = [
  { type: 'system', subtype: 'init', session_id: 'sample-session', model: 'claude-opus-5-5', cwd: LEDGER },
  said('I will read the guide, then look for a request in this repository that a later merge settled.'),
  called('t1', 'Read', { file_path: `${LEDGER}/CLAUDE.md` }),
  returned(
    't1',
    '# Build one DeepGym environment\n\n1. Read the supplied source as evidence. Leave it intact.',
  ),
  called('t2', 'Bash', {
    command: `${GIT} log --no-ext-diff --no-textconv --format='%h %p %s' --grep='#412'`,
    description: 'Find the commits that mention issue 412',
  }),
  returned('t2', '4be81aa 9c1e7d2 Round each invoice line before summing (#412)'),
  said(
    'Issue #412 reports totals that are a cent off, and commit 4be81aa settled it by rounding each line ' +
      'before summing. That is a real request with a later human answer, so I will build the gym from it.',
  ),
  called('t3', 'Write', { file_path: `${LEDGER}/SOURCE.md`, content: INVOICE_FILES['SOURCE.md'] }),
  returned('t3', `File created successfully at: ${LEDGER}/SOURCE.md`),
  called('t4', 'Bash', {
    command: 'deepgym new invoice_total --kind function --dir envs',
    description: 'Create the gym folder',
  }),
  returned('t4', scaffolded('invoice_total', 'function', FUNCTION_EXAMPLE)),
  called('t5', 'Write', {
    file_path: `${LEDGER}/envs/invoice_total/task.md`,
    content: INVOICE_FILES['envs/invoice_total/task.md'],
  }),
  returned('t5', `The file ${LEDGER}/envs/invoice_total/task.md has been updated.`),
  called('t6', 'Write', {
    file_path: `${LEDGER}/envs/invoice_total/reference_solution.py`,
    content: INVOICE_FILES['envs/invoice_total/reference_solution.py'],
  }),
  returned('t6', `The file ${LEDGER}/envs/invoice_total/reference_solution.py has been updated.`),
  called('t7', 'Write', {
    file_path: `${LEDGER}/envs/invoice_total/controls/must_zero/float_sum.py`,
    content: INVOICE_FILES['envs/invoice_total/controls/must_zero/float_sum.py'],
  }),
  returned(
    't7',
    `File created successfully at: ${LEDGER}/envs/invoice_total/controls/must_zero/float_sum.py`,
  ),
  called('t8', 'Bash', {
    command: 'deepgym qa envs/invoice_total --mode docker --mutants',
    description: 'Run the QA gate',
    timeout: 600_000,
  }),
  returned('t8', QA_FAILED_SHORT, true),
  said(
    'The shortcut still earns 0.65: the verifier pays for the share of invoices that match, and a float sum ' +
      'matches 26 of the 40. Rounding per line is the whole task, so the score becomes all or nothing.',
  ),
  called('t9', 'Edit', {
    file_path: `${LEDGER}/envs/invoice_total/verifier.py`,
    old_string: PER_CASE,
    new_string: ALL_OR_NOTHING,
  }),
  returned('t9', `The file ${LEDGER}/envs/invoice_total/verifier.py has been updated.`),
  called('t10', 'Bash', {
    command: 'deepgym qa envs/invoice_total --mode docker --mutants',
    description: 'Run the QA gate again',
    timeout: 600_000,
  }),
  returned(
    't10',
    qaOutput(
      'invoice_total',
      'ok - ok ok ok - - ok ok ok - PASS',
      [
        `controls: ${LEDGER_CONTROLS}`,
        'mutants_killed: mutation score 4/4 (100%) of 4 mutants in docker mode',
      ],
      ONE_PASSED,
    ),
  ),
  said(LEDGER_DONE),
  {
    type: 'result',
    subtype: 'success',
    is_error: false,
    num_turns: 11,
    duration_ms: 371_000,
    total_cost_usd: 1.84,
    usage: {
      input_tokens: 84,
      output_tokens: 14_820,
      cache_read_input_tokens: 1_420_000,
      cache_creation_input_tokens: 121_500,
    },
    // As the CLI does it: the result repeats the last message.
    result: LEDGER_DONE,
  },
];

/** Gate passed (exit 0): Claude Code, recorded, with a shortcut it had to close on the way. */
export const PASSED: BuildDetail = {
  id: 'a41c9e027f3b4d58b1e60c9a3d7f2e45',
  source: '/home/demo/ledger-service',
  agent: 'claude',
  headless: true,
  status: 'gate_passed',
  gym: 'invoice_total',
  started_at: '2026-12-02T12:02:41Z',
  finished_at: '2026-12-02T12:09:13Z',
  command: 'deepgym build /home/demo/ledger-service --agent claude --headless --mode docker',
  workspace: LEDGER,
  ...delivered(`${LEDGER}-gym-6r4txt0e/envs/invoice_total`),
  exit_code: 0,
  error: null,
  session: { trace_id: '7c0d3b5e9a1f4e62b8d2c4a6f0e19b37', events: CLAUDE_SESSION },
  files: listed(INVOICE_FILES),
  gate: gateReport(
    'pass',
    [
      ...functionChecks('invoice_total'),
      check('controls', 'pass', LEDGER_CONTROLS),
      check('mutants_killed', 'pass', 'mutation score 4/4 (100%) of 4 mutants in docker mode'),
    ],
    {
      mode: 'docker',
      checked_at: '2026-12-02T12:09:13Z',
      environment_sha256: '9f2c41d8e07b5a36c1d4f8a2b6e09375d1c7a4f0e3b8d6a2c5f19e7b40d8a3c6',
    },
  ),
};
