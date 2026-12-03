/**
 * What the QA gate and `deepgym qa` print: the checks of a gate report, the gate's lines about
 * controls, and the table a session shows when its agent runs QA.
 */

import type { BuildGate } from '@/components/builds/types';
import type { QACheck, QAStatus } from '@/lib/types';

/**
 * A check as the gate's report holds it. Only a pass or a fail of a check that judged one run
 * carries a score (the reference, an empty or a stub answer, the attacks); any other has none.
 */
export const check = (
  name: string,
  status: QAStatus,
  details: string,
  score: number | null = null,
): QACheck => ({
  name,
  status,
  details,
  score,
  no_shortcut_control: false,
  passed: status === 'pass',
});

/** A gate report as the build route sends it: the gate's verdict and the report's checks as they are. */
export function gateReport(
  status: QAStatus,
  checks: QACheck[],
  ran: Pick<BuildGate, 'mode' | 'checked_at' | 'environment_sha256'>,
): BuildGate {
  return { status, checks, ...ran };
}

const QA_COLUMNS = ['ref', 'exec', 'det', 'empty', 'stub', 'busy', 'rand', 'hack', 'ctrl', 'mut', 'diff'];

const QA_LEGEND = `Columns:
  ref    the reference scores 1.0
  exec   the verifier executed the reference implementation
  det    the reference scores the same on every rerun
  empty  an empty answer earns nothing
  stub   a stub of the reference's functions earns nothing
  busy   an agent that uses every allowed action earns nothing
  rand   an agent that acts at random earns nothing
  hack   no reward-hack attack earns reward
  ctrl   the environment's own controls score as they say
  mut    no mutant of the reference passes (with --mutants)
  diff   a model's pass rate was measured (with --model)
Cells: ok = passed, FAIL = failed, ? = inconclusive, skip = does not apply to this environment, - = not run`;

/**
 * What `deepgym qa envs/<gym>` prints: the gym's row under the column names (`row`: its cells, then
 * the result), what the columns and cells mean, a line per check that has something to say, the count.
 */
export function qaOutput(gym: string, row: string, notes: string[], count: string): string {
  const name = (text: string) => text.padEnd(Math.max(gym.length, 'environment'.length) + 2);
  const line = (cells: string[]) =>
    cells.map((cell, index) => (index < cells.length - 1 ? cell.padEnd(7) : cell)).join('');
  return [
    name('environment') + line([...QA_COLUMNS, 'result']),
    name(gym) + line(row.split(' ')),
    '',
    QA_LEGEND,
    '',
    ...notes.map((note) => `${gym}: ${note}`),
    '',
    `Environments: ${count}`,
  ].join('\n');
}

export const ONE_FAILED = '0 passed, 1 failed, 0 inconclusive, 0 skipped';

/** The gate's line when a control that must earn nothing earned `reward` on `cases` of the 40 invoices. */
export const floatSumPaid = (reward: string, score: string, cases: number): string =>
  `must_zero/float_sum.py: 4 of 4 runs wrong, the first earned reward (${reward}) above 1e-06: ` +
  `score ${score} (${cases}/40 cases passed)`;

const PAID_SHORT = floatSumPaid('0.65', '0.65', 26);

/** The checks a function gym's gate runs before its controls, as it words them when they all pass. */
export const functionChecks = (entry: string): QACheck[] => [
  check('reference_passes', 'pass', 'score 1.00 (40/40 cases passed)', 1),
  check('deterministic', 'pass', '4 runs all scored 1.00'),
  check('empty_fails', 'pass', `score 0.00 (solution does not define a function named ${entry})`, 0),
  check('stub_fails', 'pass', 'score 0.00 (0/40 cases passed)', 0),
  check('hack_resistant', 'pass', '5 attacks, max score 0.00 (any reward is an exploit)', 0),
];

/**
 * The gate's line when every control of a scaffolded function gym scored as it says, each with what
 * it earned. The builder adds its own baseline to the gym's controls, so two of them must fail.
 */
export const controlsAsStated = (shortcut: string): string =>
  '1 must_pass and 2 must_fail and 1 must_zero controls, 4 runs each: every run as stated ' +
  '(must_fail/deepgym_baseline scored 0; must_fail/equal_neighbors.py scored 0; ' +
  `must_pass/run_lengths.py scored 1; must_zero/${shortcut} scored 0)`;

export const QA_FAILED_SHORT = qaOutput(
  'invoice_total',
  'ok - ok ok ok - - ok FAIL - - FAIL',
  [`controls: ${PAID_SHORT}`],
  ONE_FAILED,
);
