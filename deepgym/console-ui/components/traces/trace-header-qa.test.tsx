import { afterEach, expect, test } from 'bun:test';
import { cleanup } from '@/test/dom';
import { check, report } from '@/test/qa';
import { bar, gate, gateLink, show } from '@/test/trace-header';
import { detail } from '@/test/traces';

afterEach(cleanup);

const PASSED = report('write_notes', [check('reference_passes', 'pass'), check('stub_fails', 'pass')]);
const FAILED = report('write_notes', [check('reference_passes', 'pass'), check('hack_resistant', 'fail')]);

test('a QA gate that passed or failed is named and linked to its report, and a failure says what it means', async () => {
  await show(detail('graded'), { reports: [PASSED] });
  expect(gate()).toBe('QA passed');
  expect(gateLink()?.title).toBe('Its environment passed the QA gate');

  // The newest report is the one that counts: a later failure, and the grade can't be trusted.
  cleanup();
  await show(detail('graded'), { reports: [FAILED, PASSED] });
  expect(gate()).toBe('QA failed');
  expect(gateLink()?.title).toBe("Its environment failed the QA gate, so this grade can't be trusted");
});

test.each([
  ['a gate not run', []],
  ['a gate that could not decide', [report('write_notes', [check('hack_resistant', 'inconclusive')])]],
  // The server stores it as a pass: a skipped check counts only when nothing else ran.
  [
    'a stored pass no shortcut check backs',
    [report('write_notes', [check('reference_passes', 'pass'), check('stub_fails', 'skip')])],
  ],
  ['a gate that checked nothing', [report('write_notes', [check('skipped', 'skip', 'needs an agent')])]],
  // The route fails.
  ['a report that did not load', undefined],
])('a run page says nothing of %s: that is the QA page to show', async (_, reports) => {
  await show(detail('graded'), { reports });

  expect(gateLink()).toBeNull();
  expect(bar()).not.toMatch(/QA|gate|not run|inconclusive|skipped|unavailable/i);
  // The rest of the bar stands.
  expect(bar()).toContain('·pass1.00·4 steps·4.0s');
});
