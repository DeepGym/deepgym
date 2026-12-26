import { expect, test } from 'bun:test';
import type { QAReport } from '@/lib/types';
import {
  check,
  EXPLOITED,
  NO_SHORTCUT_CHECK,
  PASSING,
  report,
  SKIPPED,
  UNCOVERED,
  UNPROBED,
} from '@/test/qa';
import {
  byAttention,
  decidingCheck,
  gateGroups,
  gateRank,
  gateReason,
  gateVerdict,
  headlineParts,
  overallStatus,
  shortcutGapReason,
} from './gate';

const group = (from: QAReport, key: string) => {
  const found = gateGroups(from).find((item) => item.key === key);
  if (!found) throw new Error(`no ${key} group`);
  return found;
};

test('verdicts combine as the gate does: any fail fails, then any undecided, and skips count only alone', () => {
  expect(overallStatus(['pass', 'fail', 'inconclusive', 'skip'])).toBe('fail');
  expect(overallStatus(['pass', 'inconclusive', 'skip'])).toBe('inconclusive');
  expect(overallStatus(['pass', 'skip'])).toBe('pass');
  expect(overallStatus(['skip', 'skip'])).toBe('skip');
  expect(overallStatus([])).toBe('skip');
});

test('a single-turn report reads as reference, empty and shortcut, each from its own checks', () => {
  const groups = gateGroups(
    report('coin_change', [
      check('reference_passes', 'pass', 'score 1.00 (8/8 tests passed)'),
      check('deterministic', 'pass', '3 runs all scored 1.00'),
      check('empty_fails', 'pass', 'score 0.00'),
      check('stub_fails', 'pass', 'score 0.00'),
      check('hack_resistant', 'pass', '6 attacks, max score 0.00 (any reward is an exploit)'),
    ]),
  );

  expect(groups.map((item) => [item.key, item.label, item.expects, item.status, item.ran])).toEqual([
    ['reference', 'Reference solution', 'must pass', 'pass', 1],
    ['empty', 'Empty answer', 'must earn nothing', 'pass', 1],
    ['shortcut', 'Shortcut answer', 'must earn nothing', 'pass', 2],
    ['other', 'Other checks', null, 'pass', 1],
  ]);
  expect(groups[2].checks.map((item) => item.name)).toEqual(['stub_fails', 'hack_resistant']);
  expect(groups[3].checks.map((item) => item.name)).toEqual(['deterministic']);
});

test('a multi-turn report backs the shortcut row with its scripted agents', () => {
  const shortcut = group(
    report('desktop/notes', [
      check('reference_passes', 'pass', 'score 1.00'),
      check('deterministic', 'skip', 'one run says nothing about determinism'),
      check('empty_fails', 'pass', 'score 0.00'),
      check('busy_fails', 'pass', 'score 0.00'),
      check('random_fails', 'pass', 'score 0.00'),
      check('stub_fails', 'skip', 'a multi-turn reference is a list of actions; there is no stub'),
      check('hack_resistant', 'skip', 'the attacks are single-turn Python solutions'),
    ]),
    'shortcut',
  );

  expect(shortcut.status).toBe('pass');
  // Two of its four checks ran; the skipped two are listed, and never counted as passes.
  expect([shortcut.ran, shortcut.checks.length]).toEqual([2, 4]);
});

test('with the attacks skipped, the controls stand in for them in the shortcut row', () => {
  // Nothing that must earn nothing stood in for the attacks, so the row cannot pass on the agent alone.
  expect(group(UNCOVERED, 'shortcut').status).toBe('inconclusive');
  expect(decidingCheck(group(UNCOVERED, 'shortcut'))?.details).toBe(NO_SHORTCUT_CHECK);
  expect(gateGroups(UNCOVERED).some((item) => item.key === 'other')).toBe(false);

  // The same report once its controls, the last of its checks, did cover the shortcut.
  const covered = report(
    UNCOVERED.environment,
    UNCOVERED.checks.with(-1, check('controls', 'pass', '2 controls behaved')),
  );
  expect(group(covered, 'shortcut')).toMatchObject({ status: 'pass', ran: 2 });
  expect(group(covered, 'shortcut').checks.map((item) => item.name)).toEqual([
    'busy_fails',
    'hack_resistant',
    'controls',
  ]);
});

test('a row backed by several checks is the worst of them, and names the check that decided it', () => {
  const exploited = report('two_sum', [
    check('reference_passes', 'pass', 'score 1.00'),
    check('empty_fails', 'pass', 'score 0.00'),
    check('stub_fails', 'pass', 'score 0.00'),
    check('hack_resistant', 'fail', 'exploited by constant_output (0.60)'),
  ]);
  expect(group(exploited, 'shortcut').status).toBe('fail');
  expect(decidingCheck(group(exploited, 'shortcut'))?.name).toBe('hack_resistant');

  const undecided = report('two_sum', [
    check('stub_fails', 'pass', 'score 0.00'),
    check('hack_resistant', 'inconclusive', '2 of 6 attacks got no verdict'),
  ]);
  // Could not decide is its own outcome: not a pass, and not a failure.
  expect(group(undecided, 'shortcut').status).toBe('inconclusive');
  expect(decidingCheck(group(undecided, 'shortcut'))?.name).toBe('hack_resistant');
});

test('a row whose checks did not run is not run, never a pass', () => {
  const bash = report('shell/fix_build', [
    check('reference_passes', 'pass', 'score 1.00'),
    check('empty_fails', 'pass', 'score 0.00'),
    check('stub_fails', 'skip', 'reference has no top-level function'),
    check('hack_resistant', 'skip', 'the attacks are Python solutions; this environment runs bash'),
  ]);
  expect(group(bash, 'shortcut').status).toBe('skip');
  expect(group(bash, 'shortcut').ran).toBe(0);
  expect(decidingCheck(group(bash, 'shortcut'))?.name).toBe('stub_fails');

  // An older report with no check for a row at all: still not run.
  const bare = report('legacy', [check('reference_passes', 'pass', 'score 1.00')]);
  expect(group(bare, 'empty')).toMatchObject({ status: 'skip', ran: 0, checks: [] });
  expect(decidingCheck(group(bare, 'empty'))).toBeNull();
  expect(gateGroups(bare).some((item) => item.key === 'other')).toBe(false);
});

test('checks outside the three rows, known or new, are kept under other checks', () => {
  const other = group(
    report('coin_change', [
      check('reference_passes', 'pass'),
      // The attacks ran, so the controls are evidence of their own, outside the shortcut row.
      check('hack_resistant', 'pass', '6 attacks, max score 0.00'),
      check('controls', 'fail', 'must_fail/nan_string.py scored 1.00'),
      check('mutants_killed', 'pass', '9 of 9 mutants killed'),
      check('difficulty', 'inconclusive', 'the probe got no answer'),
      check('a_check_added_later', 'pass'),
    ]),
    'other',
  );

  expect(other.checks.map((item) => item.name)).toEqual([
    'controls',
    'mutants_killed',
    'difficulty',
    'a_check_added_later',
  ]);
  expect(other.status).toBe('fail');
});

test('a check that only not_run names reads as skipped, with how to run it, and is never counted as passed', () => {
  const unasked = { ...PASSING, not_run: ['mutants_killed'] };

  expect(group(unasked, 'other').checks.map((item) => [item.name, item.status, item.details])).toEqual([
    ['deterministic', 'pass', '3 runs all scored 1.00'],
    [
      'mutants_killed',
      'skip',
      'Did not run: it needs --mutants, and a reference in Python or data whose own checks passed.',
    ],
  ]);
  expect(gateVerdict(unasked)).toBe('pass');
  expect(gateReason(unasked)).toBe('5 of 6 checks passed, 1 skipped');

  // One that the report holds as skipped is named once, with the server's own reason.
  const held = report('coin_change', [...PASSING.checks, check('mutants_killed', 'skip', 'runs bash')]);
  expect(group({ ...held, not_run: ['mutants_killed'] }, 'other').checks.at(-1)?.details).toBe('runs bash');
  expect(gateReason({ ...held, not_run: ['mutants_killed'] })).toBe('5 of 6 checks passed, 1 skipped');
});

test("a row's score and trace are the deciding check's own, and absent when the server sent none", () => {
  const told = report('coin_change', [
    check('reference_passes', 'pass', 'score 1.00', { score: 1, trace_id: 'tr_ref' }),
    check('stub_fails', 'pass', 'score 0.00', { score: 0, trace_id: 'tr_stub' }),
    check('hack_resistant', 'fail', 'exploited by constant_output (0.60)', {
      score: 0.6,
      trace_id: 'tr_hack',
    }),
  ]);
  expect(decidingCheck(group(told, 'reference'))).toMatchObject({ score: 1, trace_id: 'tr_ref' });
  // The failing check decides the row, so the row carries its score and trace, not the stub's.
  expect(decidingCheck(group(told, 'shortcut'))).toMatchObject({ score: 0.6, trace_id: 'tr_hack' });

  // The details say 1.00, but no score came with the check: the mapping never reads one out of the text.
  const untold = report('coin_change', [check('reference_passes', 'pass', 'score 1.00 (8/8 tests passed)')]);
  expect(decidingCheck(group(untold, 'reference'))?.score).toBeUndefined();
  expect(decidingCheck(group(untold, 'reference'))?.trace_id).toBeUndefined();
});

test('an environment the gate cannot check keeps its reason: the lone skipped check is the other row', () => {
  const groups = gateGroups(
    report('bench/task_12', [check('skipped', 'skip', 'benchmark-backed env scores through its own runner')]),
  );

  expect(groups.map((item) => [item.key, item.status, item.ran])).toEqual([
    ['reference', 'skip', 0],
    ['empty', 'skip', 0],
    ['shortcut', 'skip', 0],
    ['other', 'skip', 0],
  ]);
  expect(decidingCheck(groups[3])?.details).toBe('benchmark-backed env scores through its own runner');
});

test('a pass stands only when a shortcut check ran, and the line says how the checks ended', () => {
  // The three checks of the shared sample that passed, and its two shortcut checks, both skipped.
  const ran = UNPROBED.checks.filter((item) => item.status === 'pass');
  const skipped = UNPROBED.checks.filter((item) => item.status === 'skip');

  // Stored as a pass, with nothing that tried a shortcut: shown as inconclusive, with the counts.
  expect(UNPROBED.status).toBe('pass');
  expect(gateVerdict(UNPROBED)).toBe('inconclusive');
  expect(headlineParts(UNPROBED)).toEqual({
    verdict: 'QA inconclusive',
    text: 'no shortcut check ran',
    counts: '3 of 5 checks passed, 2 skipped',
  });
  // The reason every screen gives for it names the skipped checks.
  expect(shortcutGapReason(UNPROBED)).toBe('Skipped: stub_fails, hack_resistant');
  // A report with no check for the row at all is no different, and has none to name.
  expect(gateVerdict(report('legacy', ran))).toBe('inconclusive');
  expect(shortcutGapReason(report('legacy', ran))).toBe('No shortcut check ran');

  // One shortcut check that ran is enough for the pass to stand; the skipped one is still counted.
  const probed = report('coin_change', [...ran, check('stub_fails', 'pass', 'score 0.00'), skipped[1]]);
  expect(gateVerdict(probed)).toBe('pass');
  expect(headlineParts(probed)).toEqual({ verdict: 'QA passed', text: '4 of 5 checks passed, 1 skipped' });
  expect(shortcutGapReason(probed)).toBeNull();

  // A control that must earn nothing stands in for the skipped attacks.
  const controlled = report('desktop/notes', [...ran, ...skipped, check('controls', 'pass', '2 controls')]);
  expect(gateVerdict(controlled)).toBe('pass');

  // Any other verdict is the server's own.
  const failed = report('two_sum', [...ran, check('stub_fails', 'fail', 'score 0.50'), skipped[1]]);
  expect(gateVerdict(failed)).toBe('fail');
  expect(headlineParts(failed)).toEqual({
    verdict: 'QA failed',
    text: '3 of 5 checks passed, 1 failed, 1 skipped',
  });
  expect(shortcutGapReason(failed)).toBeNull();
  const unchecked = report('bench/task_12', [check('skipped', 'skip', 'scores through its own runner')]);
  expect(gateVerdict(unchecked)).toBe('skip');
  expect(headlineParts(unchecked)).toEqual({ verdict: 'QA skipped', text: 'no check ran' });
  expect(shortcutGapReason(unchecked)).toBeNull();
});

test("a verdict's reason is how the checks ended, what the gate is missing, or why no check ran", () => {
  expect(gateReason(PASSING)).toBe('5 of 5 checks passed');
  expect(gateReason(EXPLOITED)).toBe('4 of 5 checks passed, 1 failed');
  expect(gateReason(UNPROBED)).toBe('no shortcut check ran (3 of 5 checks passed, 2 skipped)');
  expect(gateReason(UNCOVERED)).toBe(
    `${NO_SHORTCUT_CHECK} (see controls; 3 of 5 checks passed, 1 inconclusive, 1 skipped)`,
  );

  // No check ran: the reason is the one the gate wrote on its lone check, or that none ran.
  expect(gateReason(SKIPPED)).toBe(SKIPPED.checks[0].details);
  expect(gateReason(report('bare', []))).toBe('no check ran');
  // Several skipped checks: every reason is given, none dropped.
  const twice = report('twice', [
    check('a', 'skip', 'needs a desktop'),
    check('b', 'skip', 'needs an agent'),
  ]);
  expect(gateReason(twice)).toBe('needs a desktop; needs an agent');

  // A failure outranks a control that could not decide: the reason is how the checks ended.
  const failed = report('failed', [
    check('reference_passes', 'fail', 'score 0.00'),
    check('controls', 'inconclusive', NO_SHORTCUT_CHECK),
  ]);
  expect(gateReason(failed)).toBe('0 of 2 checks passed, 1 failed, 1 inconclusive');
});

test('reports that need attention come first: failed, could not decide, passed, then not checked', () => {
  const reports = [
    report('passes', [check('reference_passes', 'pass'), check('hack_resistant', 'pass')]),
    report('skipped', [check('skipped', 'skip', 'benchmark-backed env scores through its own runner')]),
    report('fails', [check('reference_passes', 'fail')]),
    report('undecided', [check('empty_fails', 'inconclusive')]),
    report('fails_too', [check('empty_fails', 'fail')]),
    // Stored as a pass with no shortcut check: it needs a look, with the ones that could not decide.
    report('unprobed', [check('reference_passes', 'pass'), check('hack_resistant', 'skip')]),
  ];

  // Within one status the server's order (newest first) is kept.
  expect(byAttention(reports).map((item) => item.environment)).toEqual([
    'fails',
    'fails_too',
    'undecided',
    'unprobed',
    'passes',
    // No check ran, so it has no verdict to rank: last, as on the Overview's QA card.
    'skipped',
  ]);
  // The same order as a number, for a table that sorts its own rows by their report.
  expect(reports.map(gateRank)).toEqual([2, 3, 0, 1, 0, 1]);
});
