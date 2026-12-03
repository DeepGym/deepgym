import { afterEach, expect, test } from 'bun:test';
import { cleanup, notices } from '@/test/dom';
import {
  check,
  NO_SHORTCUT_CHECK,
  PASSING,
  report,
  SKIPPED,
  UNCOVERED,
  UNDECIDED,
  UNPROBED,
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

  expect(notices('status')).toEqual(['QA inconclusive: 4 of 5 checks passed, 1 inconclusive']);
  expect(notices('alert')).toEqual([]);
  expect(rows().at(-2)).toEqual([
    'hack_resistant',
    'Shortcut answer',
    'inconclusive',
    '1 of 5 attacks got no verdict: overflow (sandbox_error)',
  ]);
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

  expect(notices('status')).toEqual([`QA inconclusive: ${NO_SHORTCUT_CHECK}`]);
  // The controls stand in for the attacks, so the shortcut row is the one that could not pass.
  expect(rows().at(-1)).toEqual(['controls', 'Shortcut answer', 'inconclusive', NO_SHORTCUT_CHECK]);
  expect([...document.querySelectorAll('ul > li')].map((row) => row.textContent)[2]).toBe(
    'Shortcut answer must earn nothinginconclusive',
  );
});

test('a failed report names the inconclusive checks and the skipped ones apart', async () => {
  await open(
    report('group_anagrams', [
      check('reference_passes', 'pass', 'score 1.00'),
      check('empty_fails', 'fail', 'score 0.25: earned reward without doing the task'),
      check('stub_fails', 'skip', 'reference has no top-level function'),
      check('hack_resistant', 'inconclusive', '1 of 5 attacks got no verdict: overflow (sandbox_error)'),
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
