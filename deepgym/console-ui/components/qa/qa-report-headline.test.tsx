import { afterEach, expect, test } from 'bun:test';
import { cleanup, notices } from '@/test/dom';
import {
  check,
  LOST_ATTACK,
  NO_SHORTCUT_CHECK,
  PASSING,
  report,
  SKIPPED,
  UNCOVERED,
  UNDECIDED,
  UNPROBED,
  undecided,
} from '@/test/qa';
import { open, rows } from '@/test/qa-report';

afterEach(cleanup);

test('a report that passed says how many of its checks passed', async () => {
  await open(PASSING);

  expect(notices('status')).toEqual(['QA passed: 5 of 5 checks passed']);
  expect(notices('alert')).toEqual([]);
  expect(document.querySelector('[role="status"]')?.className).toContain('text-verdict-pass');
});

test('a pass with no shortcut check reads inconclusive, with the skipped checks listed and never in green', async () => {
  expect(UNPROBED.status).toBe('pass');
  await open(UNPROBED);

  expect(notices('status')).toEqual([
    'QA inconclusive: no shortcut check ran (3 of 5 checks passed, 2 skipped)',
  ]);
  const notice = document.querySelector('[role="status"]');
  expect(notice?.className).toContain('text-verdict-partial');
  expect(notice?.className).not.toContain('verdict-pass');
  expect([...document.querySelectorAll('ul > li')].map((row) => row.textContent)[2]).toBe(
    'Shortcut answer must earn nothingskipped',
  );
  expect(rows().filter((row) => row[2] === 'skipped')).toEqual([
    ['stub_fails', 'Shortcut answer', 'skipped', 'reference has no top-level function'],
    [
      'hack_resistant',
      'Shortcut answer',
      'skipped',
      'the verifier rejects every attack as a malformed answer',
    ],
  ]);
});

test('a report the gate could not decide is its own outcome: not a pass, and not a failure', async () => {
  await open(UNDECIDED);

  expect(notices('status')).toEqual([
    'QA inconclusive, see hack_resistant: 1 of 5 attacks got no verdict: E2B failed: Connection refused (4 of 5 checks passed, 1 inconclusive)',
  ]);
  expect(notices('alert')).toEqual([]);
  expect(rows().at(-2)).toEqual(['hack_resistant', 'Shortcut answer', 'inconclusive', LOST_ATTACK.details]);
  // The gate row it backs keeps to the verdict: the table beside it has the details, said once.
  const gate = [...document.querySelectorAll('ul > li')].map((row) => row.textContent);
  expect(gate).toEqual([
    'Reference solution must passpass',
    'Empty answer must earn nothingpass',
    'Shortcut answer must earn nothinginconclusive',
    'Other checkspass',
  ]);
});

test('with the attacks skipped and no control that must earn nothing, the headline says what is missing', async () => {
  await open(UNCOVERED);

  expect(notices('status')).toEqual([
    `QA inconclusive, see controls: ${NO_SHORTCUT_CHECK} (3 of 5 checks passed, 1 inconclusive, 1 skipped)`,
  ]);
  // The controls stand in for the attacks, so the shortcut row is the one that could not pass.
  expect(rows().at(-1)).toEqual(['controls', 'Shortcut answer', 'inconclusive', NO_SHORTCUT_CHECK]);
  expect([...document.querySelectorAll('ul > li')].map((row) => row.textContent)[2]).toBe(
    'Shortcut answer must earn nothinginconclusive',
  );
});

test('however much a verifier printed, the headline is two lines at most and the details keep all of it', async () => {
  const printed = undecided('verifier-prints');
  await open(printed);

  const line =
    'QA inconclusive, see reference_passes: The verifier crashed, could not be uploaded, or printed no valid verdict, so it judged nothing (0 of 7 checks passed, 7 inconclusive)';
  expect(notices('status')).toEqual([line]);
  // A test has no layout: the class that cuts it at two lines holds all of it.
  expect(document.querySelector('[role="status"] .line-clamp-2')?.textContent).toBe(line);
  expect(rows()[0]).toEqual([
    'reference_passes',
    'Reference solution',
    'inconclusive',
    printed.checks[0].details,
  ]);
  expect(printed.checks[0].details.split('.\\n')).toHaveLength(400);
});

test('a failed report names the inconclusive checks and the skipped ones apart', async () => {
  await open(
    report('group_anagrams', [
      check('reference_passes', 'pass', 'score 1.00'),
      check('empty_fails', 'fail', 'score 0.25: earned reward without doing the task'),
      check('stub_fails', 'skip', 'reference has no top-level function'),
      LOST_ATTACK,
    ]),
  );

  expect(notices('alert')).toEqual(['QA failed: 1 of 4 checks passed, 1 failed, 1 inconclusive, 1 skipped']);
});

test('an environment that was not checked says so and keeps the reason, as a skipped check', async () => {
  await open(SKIPPED);

  expect(notices('status')).toEqual(['QA skipped: no check ran']);
  expect(notices('alert')).toEqual([]);
  expect(rows()).toEqual([
    [
      'skipped',
      'Other checks',
      'skipped',
      'multi-turn env without reference_actions.json needs an agent; the gate checks single-turn envs and replayable multi-turn ones',
    ],
  ]);
});
