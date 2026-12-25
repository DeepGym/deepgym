import { afterEach, expect, test } from 'bun:test';
import type { QAReport } from '@/lib/types';
import { cleanup, render } from '@/test/dom';
import { GLOSSARY, renderExplained, tipOnFocus } from '@/test/glossary';
import {
  check,
  EXPLOITED,
  NO_SHORTCUT_CHECK,
  report,
  SKIPPED,
  TRACED,
  UNCOVERED,
  UNDECIDED,
  UNPROBED,
} from '@/test/qa';
import { GateRows } from './gate-rows';

afterEach(cleanup);

/** Render a report's gate rows, as an environment's QA gate tab draws them. */
async function open(gated: QAReport) {
  cleanup();
  const { container } = await render(<GateRows report={gated} />);
  return container;
}

/** The text of each gate row: its label and verdict, then what it says under them. */
const rows = async (gated: QAReport) =>
  [...(await open(gated)).querySelectorAll('li')].map((row) => row.textContent);

/** Links to traces. Next drops the slash before the query here; a build with trailingSlash keeps it. */
const traceLinks = (within: Element) =>
  [...within.querySelectorAll('a[href^="/traces/"]')].map((link) =>
    link.getAttribute('href')?.replace('/?', '?'),
  );

test("a check's details are shown whole and wrapped, never cut", async () => {
  const details = `exploited by hardcoded (0.60), pattern (0.40)\n${'a survivor the verifier let through; '.repeat(40)}end of details`;
  const container = await open(
    report('two_sum', [
      check('reference_passes', 'pass', 'score 1.00'),
      check('hack_resistant', 'fail', details),
    ]),
  );

  const line = [...container.querySelectorAll('li span')].find((item) =>
    item.textContent?.startsWith('hack_resistant '),
  );
  expect(line?.textContent).toBe(`hack_resistant ${details}`);
  expect(line?.className).toContain('whitespace-pre-wrap');
  expect(line?.className).toContain('break-words');
  // Nothing clips text or hides it behind a tooltip.
  expect(
    container.querySelector('[class*="truncate"], [class*="line-clamp"], [class*="ellipsis"], [title]'),
  ).toBeNull();
});

test('each row has the check that decided it and the details as the server wrote them', async () => {
  expect(await rows(EXPLOITED)).toEqual([
    // The check came with no score, so the row reads "pass": the 1.00 is the server's own details text.
    'Reference solution must passpassreference_passes score 1.00 (6/6 tests passed)',
    'Empty answer must earn nothingpassempty_fails score 0.00 (0/6 tests passed)',
    // The worst of its two checks. Both ran, which goes without saying.
    'Shortcut answer must earn nothingfailhack_resistant exploited by hardcoded (0.60), pattern (0.40)',
    'Other checkspassdeterministic 3 runs all scored 1.00',
  ]);
  // No trace came with any check, so no row links to one.
  expect(traceLinks(await open(EXPLOITED))).toEqual([]);
});

test('a row shows a score and links to a trace only when its check carries them', async () => {
  expect(await rows(TRACED)).toEqual([
    'Reference solution must passpassreference_passes score 1.00 (notes/out.txt says hello)Score 1.00Trace',
    'Empty answer must earn nothingpassempty_fails score 0.00 (notes/out.txt is missing)Score 0.00Trace',
    // The row carries the failing check's own score and trace, then names the two that did not run.
    'Shortcut answer must earn nothingfailbusy_fails score 0.50 (notes/out.txt exists): earned reward without doing the taskScore 0.50TraceSkipped: stub_fails, hack_resistant',
    // The check that decided this row came with neither.
    'Other checkspassdeterministic 2 runs all scored 1.00',
  ]);
  expect(traceLinks(await open(TRACED))).toEqual([
    '/traces/detail?id=3f9a1c07d2e84b6c9a5d0e17f4b2c681',
    '/traces/detail?id=8b2d4e6f1a3c4d5e9f7a0b1c2d3e4f5a',
    '/traces/detail?id=c41e7a9d5b0f4f2e8d6c3b1a09f8e7d6',
  ]);
});

test('a row the gate could not decide, or where nothing ran, never reads as a pass or a failure', async () => {
  const undecided = (await rows(UNDECIDED))[2];
  expect(undecided).toBe(
    'Shortcut answer must earn nothinginconclusivehack_resistant 1 of 5 attacks got no verdict: overflow (Attack could not run: SandboxUnreachableError: E2B failed: Connection refused)',
  );
  expect(undecided).not.toMatch(/\b(pass|fail)\b|0\.00|0%/);

  // Nothing ran in the shortcut row: each skipped check is named with the server's reason.
  expect((await rows(UNPROBED))[2]).toBe(
    'Shortcut answer must earn nothingskippedstub_fails reference has no top-level functionhack_resistant the verifier rejects every attack as a malformed answer',
  );

  // Nothing ran at all: every row says so, and the reason stays as the server wrote it.
  expect(await rows(SKIPPED)).toEqual([
    'Reference solution must passskipped',
    'Empty answer must earn nothingskipped',
    'Shortcut answer must earn nothingskipped',
    'Other checksskippedskipped multi-turn env without reference_actions.json needs an agent; the gate checks single-turn envs and replayable multi-turn ones',
  ]);
});

test('with the attacks skipped, the controls answer for the shortcut row, and none of them is not a pass', async () => {
  expect(await rows(UNCOVERED)).toEqual([
    'Reference solution must passpassreference_passes score 1.00',
    'Empty answer must earn nothingpassempty_fails score 0.00',
    // The agent that only keeps busy earned nothing, but nothing stood in for the attacks.
    `Shortcut answer must earn nothinginconclusivecontrols ${NO_SHORTCUT_CHECK}Skipped: hack_resistant`,
  ]);
});

test('a check named in a row, run or skipped, says in its tooltip what it checks', async () => {
  cleanup();
  await renderExplained(<GateRows report={UNCOVERED} />);

  expect(await tipOnFocus('empty_fails')).toBe(`empty_fails: ${GLOSSARY.checks.empty_fails}`);
  // Skipped, in the row's list of names.
  expect(await tipOnFocus('hack_resistant')).toBe(`hack_resistant: ${GLOSSARY.checks.hack_resistant}`);
  // A check the glossary does not list stands alone.
  expect(await tipOnFocus('controls')).toBeUndefined();
});

test('a row keeps to its verdict where every check is listed beside the rows', async () => {
  cleanup();
  const { container } = await render(<GateRows report={TRACED} details={false} />);
  expect([...container.querySelectorAll('li')].map((row) => row.textContent)).toEqual([
    'Reference solution must passpass',
    'Empty answer must earn nothingpass',
    'Shortcut answer must earn nothingfail',
    'Other checkspass',
  ]);
});
