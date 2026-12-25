/** Why a report reads inconclusive, in the short line its row and its page open with. */

import { expect, test } from 'bun:test';
import { timeAgo } from '@/lib/format';
import { check, outlived, PASSING, report, undecided } from '@/test/qa';
import { gateReason, headlineParts, outageNote, reasonParts, shortcutGapReason } from './gate';

const RAISED = "The verifier's own code raised an error, so it judged nothing";
const NEEDS_E2B =
  'A Harbor task needs --mode e2b: local mode has no sandbox (see reference_passes; 0 of 8 checks passed, 5 inconclusive, 3 skipped)';

test.each([
  [
    'a verifier that raised before it opened the answer, for its reason and not its traceback',
    'verifier-raises',
    `${RAISED} (see reference_passes; 0 of 7 checks passed, 7 inconclusive)`,
  ],
  [
    'a verifier that printed 400 lines and no verdict',
    'verifier-prints',
    'The verifier crashed, could not be uploaded, or printed no valid verdict, so it judged nothing (see reference_passes; 0 of 7 checks passed, 7 inconclusive)',
  ],
  [
    'a verifier that was killed on one control',
    'verifier-killed-once',
    'must_pass/decimal_parse.py: Its verifier was killed (exit -9), which a machine short of memory can cause too (see controls; 6 of 7 checks passed, 1 inconclusive)',
  ],
  ['a Harbor task in local mode, for the mode it needs', 'harbor', NEEDS_E2B],
  ['the same with controls', 'harbor-controls', NEEDS_E2B],
  [
    'a sandbox provider that is down, for what its client said',
    'provider-down',
    'E2B failed: nothing answers at this address (see reference_passes; 0 of 1 check passed, 1 inconclusive)',
  ],
] as const)('the gate gives a short reason for %s', (_, gym, line) => {
  const judged = undecided(gym);

  expect(gateReason(judged)).toBe(line);
  // Other checks could not decide either, so no list blames the skipped shortcut checks.
  expect(shortcutGapReason(judged)).toBeNull();
});

test('the check a line names has the reason in its details, with what the runs printed', () => {
  for (const gym of ['verifier-raises', 'verifier-prints', 'verifier-killed-once'] as const) {
    const judged = undecided(gym);
    const { text, check: named } = reasonParts(judged);
    const { details } = judged.checks.find((item) => item.name === named) ?? { details: '' };

    expect(details.length).toBeGreaterThan(text.length);
    // The controls' reason starts with the one that could not decide, as their details do.
    for (const part of text.split('.py: ')) expect(details).toContain(part);
  }
});

test('the headline has the verdict in words, then the same reason', () => {
  expect(headlineParts(undecided('verifier-raises'))).toEqual({
    verdict: 'QA inconclusive',
    text: RAISED,
    check: 'reference_passes',
    counts: '0 of 7 checks passed, 7 inconclusive',
  });
});

test('a report from before the gate wrote reasons gives the first line of the details', () => {
  const older = report(
    'older',
    undecided('verifier-raises').checks.map(({ reason, ...rest }) => rest),
  );

  expect(reasonParts(older).text).toBe(
    `the reference got no verdict: ${RAISED}: no score (Verifier error: KeyError: 'CHF'`,
  );
});

test('a failure outranks what could not decide, and a check without a word is only counted', () => {
  const failed = report('failed', [
    check('empty_fails', 'fail', 'score 0.25: earned reward without doing the task'),
    ...undecided('verifier-raises').checks,
  ]);
  expect(reasonParts(failed)).toEqual({ text: '0 of 8 checks passed, 1 failed, 7 inconclusive' });

  expect(reasonParts(report('silent', [check('difficulty', 'inconclusive')]))).toEqual({
    text: '0 of 1 check passed, 1 inconclusive',
  });
});

test('a report that outlived a later run says so, and none that is of the last run', () => {
  const down = undecided('provider-down');
  const why = down.checks[0].reason ?? '';
  const later = '2026-12-05T09:00:00Z';

  expect(outageNote(outlived(PASSING, later, `${why}\nmore about it`))).toBe(
    `The last run, ${timeAgo(later)}, could not finish: E2B failed: nothing answers at this address`,
  );
  // That run's own report has the reason in its check.
  expect(outageNote(outlived(down, down.created_at, why))).toBeNull();
  expect(outageNote({ ...PASSING, outage: null })).toBeNull();
  expect(outageNote(PASSING)).toBeNull();
});
