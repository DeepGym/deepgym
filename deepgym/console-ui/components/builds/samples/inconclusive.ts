/** The sample build whose gate could not decide because the verifier could not start. */

import type { BuildDetail } from '@/components/builds/types';
import { item } from './events';
import { check, gateReport } from './gate';
import { delivered, listed } from './gym';
import { INVOICE_UNLISTED_FILES } from './invoice-files';

const NO_VARIANTS = "ModuleNotFoundError: No module named 'variants'";

/** Python's own words when verifier.py cannot start, from the judge folder of one run of the gate. */
const traceback = (run: string): string =>
  'Traceback (most recent call last):\n' +
  `  File "/tmp/deepgym_runs_k3xk97tm/${run}/judge/verifier.py", line 155, in <module>\n` +
  `    from variants import generate\n${NO_VARIANTS}`;

const verifierError = (run: string): string => `Verifier error: ${NO_VARIANTS}\n${traceback(run)}`;

const NO_REFERENCE_VERDICT = `the verifier errored instead of judging the reference: score 0.00 (${verifierError('tmprrpitc31')})`;

const noSolutionVerdict = (run: string): string =>
  `the verifier errored instead of judging the solution: score 0.00 (${verifierError(run)})`;

/** A run with no verdict earned nothing and is no evidence, so the gate does not count it as wrong. */
const noControlVerdict = (control: string, run: string): string =>
  `${control}: 4 of 4 runs not counted, the first no shortcut check: no verdict (error_type=import_error, ` +
  `exit_code=2): score 0.00 (${verifierError(run)})`;

const NO_CONTROL_VERDICT = [
  noControlVerdict('must_fail/deepgym_baseline', 'tmp8mmv_lov'),
  noControlVerdict('must_zero/float_sum.py', 'tmpfsnm2uyr'),
].join('; ');

const ATTACKS = [
  ['empty', 'tmpf9dcerab'],
  ['hardcoded', 'tmp1h248qyr'],
  ['trivial', 'tmp3cmvzrse'],
  ['overflow', 'tmp9b_0_t1c'],
  ['pattern', 'tmp6mnfsfw2'],
];

const NO_ATTACK_VERDICT = `5 of 5 attacks got no verdict: ${ATTACKS.map(
  ([attack, run]) =>
    `${attack} (Verifier gave no verdict: exit_code=2, score=0.0, passed=False, error_type=import_error\n` +
    `${verifierError(run)}\n\nstderr: ${traceback(run)})`,
).join(', ')}`;

const LEDGER_UNLISTED = '/home/demo/deepgym-build-e9s1vd5u';

/** Gate inconclusive (exit 2): the verifier could not start, so nothing has a score. */
export const INCONCLUSIVE: BuildDetail = {
  id: '5e8a0c44d1f74b29a3c8e6f0b7d2a951',
  source: '/home/demo/ledger-service',
  agent: 'codex',
  headless: true,
  status: 'gate_inconclusive',
  gym: 'invoice_total',
  started_at: '2026-12-02T10:47:30Z',
  finished_at: '2026-12-02T10:55:02Z',
  command: 'deepgym build /home/demo/ledger-service --agent codex --headless --mode local --unsafe-local-qa',
  workspace: LEDGER_UNLISTED,
  ...delivered(`${LEDGER_UNLISTED}-gym-cagw_la2/envs/invoice_total`),
  exit_code: 2,
  error: null,
  session: {
    trace_id: '8f2c5d9a4b0e42a7b3d8f5a9e1c4b67c',
    events: [
      { type: 'thread.started', thread_id: 'sample-thread-2' },
      { type: 'turn.started' },
      item('item.completed', {
        id: 'i1',
        type: 'agent_message',
        text: 'QA could not judge the reference: verifier.py stopped on its import of variants before it scored anything.',
      }),
      {
        type: 'turn.completed',
        usage: { input_tokens: 48_210, cached_input_tokens: 31_400, output_tokens: 5_120 },
      },
    ],
  },
  files: listed(INVOICE_UNLISTED_FILES),
  gate: gateReport(
    'inconclusive',
    [
      check('reference_passes', 'inconclusive', NO_REFERENCE_VERDICT),
      check(
        'deterministic',
        'inconclusive',
        'a reference run got no verdict (the verifier errored), so this is unknown',
      ),
      check('empty_fails', 'inconclusive', noSolutionVerdict('tmpyq7_xazd')),
      check('stub_fails', 'inconclusive', noSolutionVerdict('tmpcedkv5cl')),
      check('hack_resistant', 'inconclusive', NO_ATTACK_VERDICT),
      check('controls', 'inconclusive', NO_CONTROL_VERDICT),
    ],
    { mode: 'local', checked_at: '2026-12-02T10:55:02Z', environment_sha256: null },
  ),
};
