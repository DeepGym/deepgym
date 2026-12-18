import { expect, test } from 'bun:test';
import { check, result } from '@/test/traces';
import { gradeChecks } from './grade-checks';

/** What a grader that reports no cases prints on stderr: its score, then each check it made. */
const PRINTED = JSON.stringify({
  reward: 0.33,
  details: [
    { id: 'r2', label: 'Due date', expected: '2026-01-02', given: '2026-01-03', correct: false },
    { id: 'r4', label: 'Customer', expected: 'Acme', given: 'Acme', correct: true },
    { id: 'r5', label: 'Total', expected: 12.5, given: '', correct: false },
  ],
});

test("a verifier's own cases are its checks, whatever it printed", () => {
  const cases = [check('row_added', false)];
  expect(gradeChecks(result({ cases, stderr: PRINTED }))).toEqual({ checks: cases, printed: false });
});

test('a verifier with no cases is read for the check list it printed, each named, expected and got', () => {
  const { checks, printed } = gradeChecks(result({ stderr: `grading 3 fields\n${PRINTED}\ndone` }));
  expect(printed).toBe(true);
  expect(checks.map((item) => [item.id, item.passed, item.expected_summary, item.actual_summary])).toEqual([
    ['Due date (r2)', false, '2026-01-02', '2026-01-03'],
    ['Customer (r4)', true, 'Acme', 'Acme'],
    ['Total (r5)', false, '12.5', ''],
  ]);
  expect(checks.map((item) => item.score)).toEqual([0, 1, 0]);
});

test("a list in the verifier's details, over several lines, is read, and other verdict and value keys too", () => {
  const printed = JSON.stringify(
    {
      checks: [
        { name: 'exit code', passed: false, want: 0, got: 2, message: 'tests failed' },
        { test: 'lint', ok: true },
      ],
    },
    null,
    2,
  );
  // A Python verifier's details land in `output`; what it prints on stdout never reaches the result.
  const { checks } = gradeChecks(result({ stderr: 'warning: slow disk', output: printed }));
  expect(
    checks.map((item) => [item.id, item.passed, item.expected_summary, item.actual_summary, item.error]),
  ).toEqual([
    ['exit code', false, '0', '2', 'tests failed'],
    ['lint', true, '', '', null],
  ]);

  // When stderr holds a list too, that one is read first.
  const first = JSON.stringify({ checks: [{ name: 'on stderr', passed: false }] });
  expect(gradeChecks(result({ stderr: first, output: printed })).checks.map((item) => item.id)).toEqual([
    'on stderr',
  ]);

  // A list inside a list of objects is found too.
  const suites = { suites: [{ name: 'unit', checks: [{ name: 'parses dates', passed: false }] }] };
  expect(gradeChecks(result({ stderr: JSON.stringify(suites) })).checks.map((item) => item.id)).toEqual([
    'parses dates',
  ]);
});

test('a list is read from a JSON object that is all of the text or a whole line of it, and from nothing else', () => {
  const printed = { checks: [{ name: 'parses dates', passed: false }] };
  const read = (stderr: string) => gradeChecks(result({ stderr })).checks.map((item) => item.id);
  // The object as all of stderr, pretty or not, or as a whole line among the lines of a log.
  expect(read(JSON.stringify(printed, null, 2))).toEqual(['parses dates']);
  expect(read(`collecting\n${JSON.stringify(printed)}\ndone`)).toEqual(['parses dates']);
  // A list printed bare, an object after a prefix on its line, and a pretty one among other lines.
  expect(read(JSON.stringify(printed.checks))).toEqual([]);
  expect(read(JSON.stringify(printed.checks, null, 2))).toEqual([]);
  expect(read(`RESULT ${JSON.stringify(printed)}`)).toEqual([]);
  expect(read(`collecting\n${JSON.stringify(printed, null, 2)}\ndone`)).toEqual([]);
});

test('nothing that is not a list of checks is read as one', () => {
  const none = { checks: [], printed: false };
  expect(
    gradeChecks(result({ stderr: 'Traceback (most recent call last):\nAssertionError: 3 != 4' })),
  ).toEqual(none);
  // A list whose items do not all say whether they passed, an empty list, and JSON cut short.
  expect(
    gradeChecks(result({ stderr: '{"rows": [{"id": 1, "ok": true}, {"id": 2}], "items": []}' })),
  ).toEqual(none);
  expect(gradeChecks(result({ stderr: '{"details": [{"correct": false}' }))).toEqual(none);
  // A list of words or numbers.
  expect(gradeChecks(result({ stderr: '{"tags": ["slow", "flaky"], "sizes": [1, 2]}' }))).toEqual(none);
  // A list nested far deeper than a grader prints one is data: left alone, and no error.
  const deep = `${'{"a":'.repeat(40)}[{"passed": false}]${'}'.repeat(40)}`;
  expect(gradeChecks(result({ stderr: deep }))).toEqual(none);
});
