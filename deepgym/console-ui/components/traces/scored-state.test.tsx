import { afterEach, beforeEach, expect, test } from 'bun:test';
import { cleanup, pageText } from '@/test/dom';
import { open, setUp, tearDown } from '@/test/screen-tab';
import { check, cua, result, UNJUDGED } from '@/test/traces';

beforeEach(() => {
  setUp();
});
afterEach(tearDown);

const scored = () => document.querySelector(`section[aria-label="The app's saved state, graded"]`);
const NOT_GRADED = "The app's saved state, gradedNothing was graded: no verifier judged the end state.";

test('what was graded on a trace with no verdict says nothing was: no rows, no 0, no fail, no repeated reason', async () => {
  const trace = cua(UNJUDGED);
  // What a verifier that died half way can leave behind. It is not a verdict.
  trace.trace.result = result({
    score: 0,
    passed: false,
    error_type: 'provider_error',
    reward_components: { saved: 0 },
    cases: [check('row_added', false, { expected_summary: '12 rows', actual_summary: '11 rows' })],
  });
  await open(trace);

  // The whole section: no digit and no fail mark can hide in it.
  expect(scored()?.textContent).toBe(NOT_GRADED);
  expect(scored()?.querySelectorAll('li')).toHaveLength(0);
  // The page header gives the reason, so the tab does not say it again.
  expect(pageText()).not.toContain('was not judged, so there is no score');
  cleanup();

  // No result yet: the API opens such a trace only while its job runs it.
  await open(
    cua({ ...UNJUDGED, status: 'incomplete', error_type: null, finished_at: null, duration_ms: null }),
  );
  expect(scored()?.textContent).toBe(
    "The app's saved state, gradedNot graded yet: the episode is still running.",
  );
  expect(pageText()).not.toContain('No end event yet');
});

test('under the screen is what the verifier checked: the state the app saved, failures first', async () => {
  const trace = cua({ score: 0.5, passed: false });
  trace.trace.result = result({
    score: 0.5,
    passed: false,
    cases: [
      check('title_set', true),
      check('row_added', false, { expected_summary: '12 rows', actual_summary: '11 rows' }),
    ],
  });
  await open(trace);
  expect([...(scored()?.querySelectorAll('li') ?? [])].map((row) => row.textContent)).toEqual([
    'failrow_addedexpected 12 rowsactual 11 rows',
    'passtitle_set',
  ]);
  // A desktop verifier reads what the app saved, not screenshots: nothing here says it read the screen.
  expect(scored()?.textContent).not.toMatch(/screen/i);
});

test('in a run that passed at full marks a check that did not pass reads not scored; failed at 1.00, it fails', async () => {
  const cases = [
    check('title_set', true),
    check('row_added', false, { expected_summary: '12 rows', actual_summary: '11 rows' }),
  ];
  const rows = () => [...(scored()?.querySelectorAll('li') ?? [])].map((row) => row.textContent);
  const trace = cua();
  trace.trace.result = result({ cases });
  await open(trace);
  expect(rows()).toEqual(['not scoredrow_addedexpected 12 rowsactual 11 rows', 'passtitle_set']);
  cleanup();

  const failed = cua({ score: 1, passed: false });
  failed.trace.result = result({ score: 1, passed: false, cases });
  await open(failed);
  expect(rows()).toEqual(['failrow_addedexpected 12 rowsactual 11 rows', 'passtitle_set']);
  expect(pageText()).not.toContain('not scored');
});

test('with no checks it shows the reward components, and with neither it says so', async () => {
  const trace = cua();
  trace.trace.result = result({ reward_components: { saved: 1, formatted: 0.5 } });
  await open(trace);
  expect(scored()?.querySelectorAll('ul[aria-label="Reward components"] li')).toHaveLength(2);
  cleanup();

  await open(cua());
  expect(scored()?.textContent).toContain('The verifier reported a score with no per-check results.');
  expect(scored()?.querySelectorAll('li')).toHaveLength(0);
});
