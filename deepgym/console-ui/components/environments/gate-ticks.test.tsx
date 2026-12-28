import { afterEach, expect, test } from 'bun:test';
import type { QAReport, QAStatus } from '@/lib/types';
import { cleanup, render } from '@/test/dom';
import { check, report, SKIPPED, UNCOVERED, undecided } from '@/test/qa';
import { GateTicks } from './gate-ticks';

afterEach(cleanup);

/** A report of coin_change with these checks, each a name and its status. */
const gate = (checks: [string, QAStatus][]): QAReport =>
  report(
    'coin_change',
    checks.map(([name, status]) => check(name, status)),
  );

/** What hovering each compact mark says, in the marks' order. */
async function titles(checks: QAReport) {
  cleanup();
  const { container } = await render(<GateTicks report={checks} compact />);
  return [...container.querySelectorAll('[title]')].map((mark) => mark.getAttribute('title'));
}

/** The marks as read out: each control and its status in words. */
async function ticks(checks: QAReport | undefined) {
  cleanup();
  const { container } = await render(<GateTicks report={checks} />);
  return container.textContent;
}

test('stub, busy, random and hack checks are one shortcut mark, and any fail fails it', async () => {
  const marks = await ticks(
    gate([
      ['reference_passes', 'pass'],
      ['deterministic', 'pass'],
      ['empty_fails', 'pass'],
      ['stub_fails', 'skip'],
      ['busy_fails', 'pass'],
      ['hack_resistant', 'fail'],
    ]),
  );
  expect(marks).toBe('reference: passedempty: passedshortcut: failed');
});

test('a control with only skipped checks is skipped, one with none is not checked, and no report checks nothing', async () => {
  const partial = gate([
    ['reference_passes', 'inconclusive'],
    ['stub_fails', 'skip'],
  ]);
  expect(await ticks(partial)).toBe('reference: inconclusiveempty: not checkedshortcut: skipped');
  expect(await ticks(undefined)).toBe('not checked');
});

test('a failed or undecided check outside the controls is a fourth mark; a pass or a skip there is not', async () => {
  const failed = gate([
    ['reference_passes', 'pass'],
    ['deterministic', 'fail'],
  ]);
  expect(await ticks(failed)).toBe('reference: passedempty: not checkedshortcut: not checkedother: failed');
  expect(await ticks(gate([['load', 'inconclusive']]))).toEndWith('other: inconclusive');
  const quiet = gate([
    ['difficulty', 'pass'],
    ['mutants_killed', 'skip'],
  ]);
  expect(await ticks(quiet)).not.toContain('other');
});

test('the fourth mark says why its checks could not decide, never what a verifier printed', async () => {
  const [, , , other] = await titles(undecided('verifier-prints'));

  const crashed =
    'The verifier crashed, could not be uploaded, or printed no valid verdict, so it judged nothing';
  expect(other?.split('\n')).toEqual([
    `deterministic: inconclusive, ${crashed}`,
    // The gate wrote no reason on this one: its details are a line.
    'reference_execution: inconclusive, Unjudged, errored or truncated reference runs: 1, 2',
    'protocol: inconclusive, 4 of 4 runs got no verdict (verifier_error), so what they report is unknown',
    `controls: inconclusive, must_fail/float_math.py: ${crashed}; 1 more could not decide`,
  ]);
});

test('a pass that no shortcut check backs reads inconclusive, and says which checks were skipped', async () => {
  const unbacked = gate([
    ['reference_passes', 'pass'],
    ['empty_fails', 'pass'],
    ['stub_fails', 'skip'],
    ['hack_resistant', 'skip'],
  ]);
  expect(unbacked.status).toBe('pass');
  expect(await ticks(unbacked)).toBe('reference: passedempty: passedshortcut: inconclusive');
  expect((await titles(unbacked))[2]).toStartWith(
    'Shortcut answer must earn nothing: inconclusive. Skipped: stub_fails, hack_resistant. ',
  );

  // A report from before the gate ran shortcut checks has none to name.
  const older = gate([
    ['reference_passes', 'pass'],
    ['empty_fails', 'pass'],
  ]);
  expect(await ticks(older)).toBe('reference: passedempty: passedshortcut: inconclusive');
  expect((await titles(older))[2]).toStartWith(
    'Shortcut answer must earn nothing: inconclusive. No shortcut check ran. ',
  );

  // A report that failed on its own keeps its marks: the failure is its verdict.
  const failed = gate([
    ['reference_passes', 'fail'],
    ['stub_fails', 'skip'],
  ]);
  expect(await ticks(failed)).toBe('reference: failedempty: not checkedshortcut: skipped');
});

test("where the attacks could not run, the gym's own controls answer the shortcut mark", async () => {
  // deepgym qa asks the controls for an answer that must earn nothing when its attacks do not fit.
  const ownControls = gate([
    ['reference_passes', 'pass'],
    ['deterministic', 'pass'],
    ['empty_fails', 'pass'],
    ['stub_fails', 'skip'],
    ['hack_resistant', 'skip'],
    ['controls', 'pass'],
  ]);
  expect(await ticks(ownControls)).toBe('reference: passedempty: passedshortcut: passed');

  // With no control that must earn nothing they cannot, and the mark says which checks were skipped.
  expect(await ticks(UNCOVERED)).toBe('reference: passedempty: passedshortcut: inconclusive');
  expect((await titles(UNCOVERED))[2]).toStartWith(
    'Shortcut answer must earn nothing: inconclusive. Skipped: hack_resistant. ',
  );
});

test("a skipped report is one badge whose tooltip gives the gate's reason, or that no check ran", async () => {
  expect(await titles(SKIPPED)).toEqual([`QA skipped: ${SKIPPED.checks[0].details}`]);
  expect(await titles(gate([['skipped', 'skip']]))).toEqual(['QA skipped: no check ran']);
});
