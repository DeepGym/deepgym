/** The sample build whose gate failed, with the Claude Code session that could not close the shortcut. */

import type { BuildDetail, RawEvent } from '@/components/builds/types';
import { called, FUNCTION_EXAMPLE, returned, said, scaffolded } from './events';
import {
  check,
  floatSumPaid,
  functionChecks,
  gateReport,
  ONE_FAILED,
  QA_FAILED_SHORT,
  qaOutput,
} from './gate';
import { delivered, listed } from './gym';
import { FEW_LINES, INVOICE_FILES, INVOICE_PER_CASE_FILES, MORE_LINES } from './invoice-files';

const PAID_LONG = floatSumPaid('0.525', '0.53', 21);

const QA_FAILED_LONG = qaOutput(
  'invoice_total',
  'ok - ok ok ok - - ok FAIL - - FAIL',
  [`controls: ${PAID_LONG}`],
  ONE_FAILED,
);

const LEDGER_FAILED = '/home/demo/deepgym-build-t4w8cn2e';

const FAILED_SESSION: RawEvent[] = [
  {
    type: 'system',
    subtype: 'init',
    session_id: 'sample-session-2',
    model: 'claude-opus-5-5',
    cwd: LEDGER_FAILED,
  },
  said(
    'Issue #412 says invoice totals are a cent off, and commit 4be81aa answered it by rounding each line ' +
      'before summing. I will build the gym from that pair.',
  ),
  called('f1', 'Write', { file_path: `${LEDGER_FAILED}/SOURCE.md`, content: INVOICE_FILES['SOURCE.md'] }),
  returned('f1', `File created successfully at: ${LEDGER_FAILED}/SOURCE.md`),
  called('f2', 'Bash', { command: 'deepgym new invoice_total --kind function --dir envs' }),
  returned('f2', scaffolded('invoice_total', 'function', FUNCTION_EXAMPLE)),
  called('f3', 'Write', {
    file_path: `${LEDGER_FAILED}/envs/invoice_total/controls/must_zero/float_sum.py`,
    content: INVOICE_FILES['envs/invoice_total/controls/must_zero/float_sum.py'],
  }),
  returned(
    'f3',
    `File created successfully at: ${LEDGER_FAILED}/envs/invoice_total/controls/must_zero/float_sum.py`,
  ),
  called('f4', 'Bash', { command: 'deepgym qa envs/invoice_total --mode docker --mutants' }),
  returned('f4', QA_FAILED_SHORT, true),
  said(
    'The float sum still earns 0.65: it matches 26 of the 40 invoices. A longer invoice gives a float sum ' +
      'more chances to drift, so I will draw 4 to 8 lines instead of 2 to 6.',
  ),
  called('f5', 'Edit', {
    file_path: `${LEDGER_FAILED}/envs/invoice_total/variants.py`,
    old_string: FEW_LINES,
    new_string: MORE_LINES,
  }),
  returned('f5', `The file ${LEDGER_FAILED}/envs/invoice_total/variants.py has been updated.`),
  called('f6', 'Bash', { command: 'deepgym qa envs/invoice_total --mode docker --mutants' }),
  returned('f6', QA_FAILED_LONG, true),
  said(
    'The float sum still matches 21 of the 40 longer invoices and earns 0.525. The gym is written, but QA ' +
      'fails on the shortcut and I could not close it in this session.',
  ),
  {
    type: 'result',
    subtype: 'success',
    is_error: false,
    num_turns: 9,
    duration_ms: 702_000,
    total_cost_usd: 3.12,
    usage: {
      input_tokens: 96,
      output_tokens: 26_400,
      cache_read_input_tokens: 2_310_000,
      cache_creation_input_tokens: 208_700,
    },
    result: 'QA fails on controls: the float sum shortcut still earns 0.525.',
  },
];

/** Gate failed (exit 1): the shortcut earned reward, so the verifier pays for the old behavior. */
export const FAILED: BuildDetail = {
  id: '9b3f6d17c2a84e0f9d5b1a7e6c3f0b28',
  source: '/home/demo/ledger-service',
  agent: 'claude',
  headless: true,
  status: 'gate_failed',
  gym: 'invoice_total',
  started_at: '2026-12-02T11:20:05Z',
  finished_at: '2026-12-02T11:31:52Z',
  command: 'deepgym build /home/demo/ledger-service --agent claude --headless --mode docker',
  workspace: LEDGER_FAILED,
  ...delivered(`${LEDGER_FAILED}-gym-rav6h5lk/envs/invoice_total`),
  exit_code: 1,
  error: null,
  session: {
    trace_id: '4b8e1f5c0d6a4ec3d9f4b1c5a7e0d238',
    events: FAILED_SESSION,
  },
  files: listed(INVOICE_PER_CASE_FILES),
  gate: gateReport('fail', [...functionChecks('invoice_total'), check('controls', 'fail', PAID_LONG)], {
    mode: 'docker',
    checked_at: '2026-12-02T11:31:52Z',
    environment_sha256: '5a1e83c7f2d94b60e8c3a7f1d5b29460c4e8b3f7a2d6c1e5b9f08d3a71c6e2b4',
  }),
};
