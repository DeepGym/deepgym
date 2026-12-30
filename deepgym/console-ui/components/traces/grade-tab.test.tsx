import { afterEach, expect, mock, test } from 'bun:test';
import type { TraceQA } from '@/lib/types';
import { button, checkCells, cleanup, click, fakeFetch, pageText, render } from '@/test/dom';
import { LONG_RUN } from '@/test/long-text';
import { finding } from '@/test/trace-audit';
import { check, detail, result, UNJUDGED } from '@/test/traces';
import { GradeTab } from './grade-tab';

afterEach(cleanup);

/** The failed checks the tab says why the run failed with, each in its own item. */
const failedLines = () =>
  [...document.querySelectorAll('ul[aria-label="Failed checks"] li')].map((item) => item.textContent);

/** Whether a chip or label on the page reads exactly `word`. */
const says = (word: string) =>
  [...document.querySelectorAll('span')].some((item) => item.textContent?.trim() === word);

test('a trace with no verdict says so with no score, no 0.00, no fail, no check grid and no repeated reason', async () => {
  const trace = detail('unjudged', UNJUDGED);
  // The fixture's result holds the placeholder 0 and fail of a run nothing judged, plus what it left behind.
  trace.trace.result = result({
    score: 0,
    passed: false,
    exit_code: 1,
    error_type: 'provider_error',
    output: 'Not graded: model unreachable',
    cases: [check('row_added', false)],
  });
  await render(<GradeTab detail={trace} onSelect={() => {}} />);

  expect(says('no verdict')).toBe(true);
  expect(says('provider_error')).toBe(true);
  expect(pageText()).not.toContain('0.00');
  expect(says('fail')).toBe(false);
  expect(says('pass')).toBe(false);
  expect(checkCells()).toHaveLength(0);
  // The page header gives the reason, so the tab does not say it again.
  expect(pageText()).not.toContain('was not judged, so there is no score');
  // What the verifier printed is this tab's own part, still there to read.
  expect(pageText()).toContain('Not graded: model unreachable');
});

test('a trace with no result yet reads running, with no score, no reason and no fail', async () => {
  const trace = detail('live', {
    ...UNJUDGED,
    status: 'incomplete',
    error_type: null,
    finished_at: null,
    duration_ms: null,
  });
  await render(<GradeTab detail={trace} onSelect={() => {}} />);

  expect(says('running')).toBe(true);
  expect(says('no verdict')).toBe(false);
  expect(pageText()).not.toContain('No end event yet');
  expect(pageText()).not.toMatch(/\d\.\d\d/);
  expect(says('fail')).toBe(false);
});

test('a judged trace shows its verdict and score, then every check, the components and the verifier output', async () => {
  const trace = detail('judged', { score: 0.5, passed: false });
  trace.trace.result = result({
    score: 0.5,
    passed: false,
    output: '1 of 3 checks failed',
    stderr: 'warning: slow display',
    reward_components: { saved: 1, formatted: 0.5 },
    cases: [check('title_set', true), check('row_added', false), check('saved_to_disk', true)],
  });
  await render(<GradeTab detail={trace} onSelect={() => {}} />);

  expect(says('fail')).toBe(true);
  expect(says('0.50')).toBe(true);
  // A run that failed says why first: the checks that failed, each in a line.
  expect(pageText()).toContain('Why it failed: 1 of 3 checks failed');
  expect(failedLines()).toEqual(['row_added']);
  expect(checkCells().map((item) => item.textContent)).toEqual([
    'failrow_added',
    'passtitle_set',
    'passsaved_to_disk',
  ]);
  expect(document.querySelectorAll('ul[aria-label="Reward components"] li')).toHaveLength(2);
  expect(pageText()).toContain('Verifier output1 of 3 checks failed');
  // What it printed as it ran is its log, apart from the verdict.
  expect(pageText()).toContain(
    'Verifier logWhat the verifier printed as it ran. The verdict and score come from its result.warning: slow display',
  );

  // A check opens in place, under the grid.
  await click(checkCells()[0]);
  expect(document.querySelector('ul[aria-label="Checks"]')?.nextElementSibling?.textContent).toContain(
    'Expectednot reported',
  );
});

test('a failed run whose verifier only printed its checks says why from them, and where they came from', async () => {
  const trace = detail('printed', { score: 0.33, passed: false });
  const details = [
    { id: 'r2', label: 'Due date', expected: '2026-01-02', given: '2026-01-03', correct: false },
    { id: 'r4', label: 'Customer', expected: 'Acme', given: 'Acme', correct: true },
    { id: 'r5', label: 'Total', expected: '12.50', given: '', correct: false },
  ];
  trace.trace.result = result({
    score: 0.33,
    passed: false,
    stderr: JSON.stringify({ reward: 0.33, details }),
  });
  await render(<GradeTab detail={trace} onSelect={() => {}} />);

  expect(pageText()).toContain('Why it failed: 2 of 3 checks failed');
  expect(failedLines()).toEqual([
    'Due date (r2): expected 2026-01-02, got 2026-01-03',
    'Total (r5): expected 12.50, got nothing',
  ]);
  expect(checkCells()).toHaveLength(3);
  expect(pageText()).toContain(
    'Read from what the verifier printed: its result has a score but no list of checks.',
  );

  // A run that passed lists its checks under their usual title, and none it printed is called its own.
  // Just under full marks, a check that did not pass lowered its score: it failed.
  const passed = detail('passed', { score: 0.996 });
  passed.trace.result = result({
    score: 0.996,
    cases: [check('title_set', true), check('row_added', false)],
  });
  cleanup();
  await render(<GradeTab detail={passed} onSelect={() => {}} />);
  expect(pageText()).toContain('Checks: 1 of 2 failed');
  expect(says('fail')).toBe(true);
  expect(pageText()).not.toContain('Why it failed');
  expect(pageText()).not.toContain('Read from what the verifier printed');
});

test('a run its verifier failed at 1.00 keeps its failed check: it never reads not scored', async () => {
  const trace = detail('failed-full', { score: 1, passed: false });
  trace.trace.result = result({
    score: 1,
    passed: false,
    cases: [
      check('title_set', true),
      check('row_added', false, { expected_summary: '12 rows', actual_summary: '11 rows' }),
    ],
  });
  await render(<GradeTab detail={trace} onSelect={() => {}} />);

  expect(pageText()).toContain('Why it failed: 1 of 2 checks failed');
  expect(failedLines()).toEqual(['row_added: expected 12 rows, got 11 rows']);
  expect(says('fail')).toBe(true);
  expect(pageText()).not.toContain('not scored');
  expect(pageText()).not.toContain('did not count toward its score');
});

test('a run that scored full marks shows a check that did not pass as not scored, never as failed', async () => {
  const trace = detail('full');
  const details = [
    { id: 'r1', label: 'Total', expected: '12.50', given: '12.50', correct: true },
    { id: 'r2', label: 'Note', expected: 'Paid in full', given: 'paid', correct: false },
  ];
  // The verifier scores the total alone; it prints the note's check too.
  trace.trace.result = result({ stderr: JSON.stringify({ reward: 1, details }) });
  await render(<GradeTab detail={trace} onSelect={() => {}} />);

  expect(pageText()).toContain('Checks: 1 passed, 1 not scored');
  expect(pageText()).toContain(
    'The run scored 1.00, so a check that did not pass did not count toward its score.',
  );
  expect(failedLines()).toEqual([]);
  expect(says('fail')).toBe(false);
  expect(checkCells().map((item) => item.textContent)).toEqual(['not scoredNote (r2)', 'passTotal (r1)']);
  // Open, it says so where a score of 0 stood.
  await click(checkCells()[0]);
  const open = document.querySelector('ul[aria-label="Checks"]')?.nextElementSibling?.textContent;
  expect(open).toContain('Scorenot scored');
  expect(open).not.toContain('0.00');
  // A check that passed shows its score.
  await click(checkCells()[1]);
  const passing = document.querySelector('ul[aria-label="Checks"]')?.nextElementSibling?.textContent;
  expect(passing).toContain('Score1.00');
  expect(passing).not.toContain('not scored');

  // With every check passed, none went unscored: no note.
  cleanup();
  const all = detail('all-passed');
  all.trace.result = result({ cases: [check('title_set', true), check('row_added', true)] });
  await render(<GradeTab detail={all} onSelect={() => {}} />);
  expect(pageText()).toContain('Checks: all 2 passed');
  expect(pageText()).not.toContain('did not count toward its score');
});

test('a long failed check shows whole, wrapped, and a very long one folds: no line is cut or left to hover', async () => {
  const trace = detail('long', { score: 0, passed: false });
  const items = (price: string) =>
    Array.from({ length: 30 }, (_, at) => `item ${at + 1} at ${price}`).join(', ');
  const details = [
    { label: 'Total', expected: items('12.50'), given: items('12.05'), correct: false },
    { label: 'Notes', expected: 'n'.repeat(1600), given: '', correct: false },
  ];
  trace.trace.result = result({ score: 0, passed: false, stderr: JSON.stringify({ details }) });
  await render(<GradeTab detail={trace} onSelect={() => {}} />);

  const list = document.querySelector('ul[aria-label="Failed checks"]');
  // A phone has no hover, so nothing in a line is cut by its width or kept for a tooltip.
  expect(list?.querySelectorAll('.truncate, [title]')).toHaveLength(0);
  // Both values whole, each hundreds of characters long.
  expect(failedLines()[0]).toBe(`Total: expected ${items('12.50')}, got ${items('12.05')}`);
  // One longer than the tab shows at once folds, with a button that shows all of it.
  expect(list?.querySelector('button')?.textContent).toBe('Show all 1,629 characters');
});

test('a failed check that errored says its error after its name', async () => {
  const trace = detail('errored', { score: 0, passed: false });
  trace.trace.result = result({
    score: 0,
    passed: false,
    cases: [
      check('saved_to_disk', false, { error: 'PermissionError: notes/out.txt', expected_summary: 'a file' }),
    ],
  });
  await render(<GradeTab detail={trace} onSelect={() => {}} />);

  expect(failedLines()).toEqual(['saved_to_disk: PermissionError: notes/out.txt']);
});

test('a truncated episode names every limit that can have ended it, and a whole one says nothing', async () => {
  const cut = detail('cut', { verdict: 'fail', score: 0, passed: false });
  cut.trace.result = result({ score: 0, passed: false, truncated: true });
  const { rerender } = await render(<GradeTab detail={cut} onSelect={() => {}} />);
  // The verdict stays beside it: a cut-off episode was still judged.
  expect(says('fail')).toBe(true);
  expect(pageText()).toContain(
    "Truncated: a turn, time, cost, output or token limit, or the environment's step limit, ended the episode before the agent finished.",
  );

  await rerender(<GradeTab detail={detail('whole')} onSelect={() => {}} />);
  expect(pageText()).not.toContain('Truncated');
});

test('a verdict with nothing else reported says so in one line', async () => {
  const trace = detail('bare');
  trace.trace.result = result({ output: '' });
  await render(<GradeTab detail={trace} onSelect={() => {}} />);
  expect(says('pass')).toBe(true);
  expect(says('1.00')).toBe(true);
  expect(pageText()).toContain('The verifier reported a score with no output, checks or components.');
});

test('earlier grades keep their own verdicts, and one with no verdict shows no score', async () => {
  const trace = detail('regraded');
  trace.trace.prior_results = [
    result({ score: 0, passed: false, error_type: 'sandbox_error', output: 'sandbox died' }),
    result({ score: 0.25, passed: false, output: 'first real grade' }),
  ];
  trace.prior_grades = [
    { has_verdict: false, score: null, passed: null, error_type: 'sandbox_error' },
    { has_verdict: true, score: 0.25, passed: false, error_type: null },
  ];
  await render(<GradeTab detail={trace} onSelect={() => {}} />);

  expect([...document.querySelectorAll('ol li')].map((item) => item.textContent)).toEqual([
    'Grade 1no verdictsandbox_errorsandbox died',
    'Grade 2fail0.25first real grade',
  ]);
});

test('a trace audit finding selects its step by position, and one for a step not loaded yet selects nothing', async () => {
  fakeFetch(() =>
    Response.json({
      trace_id: 'graded',
      checks: ['grader_tampering'],
      findings: [finding({ step: 3 }), finding({ step: 9 })],
    } satisfies TraceQA),
  );
  const onSelect = mock((_index: number) => {});
  await render(<GradeTab detail={detail('graded')} onSelect={onSelect} />);
  // The checks of one trace are its audit: "QA" is the gate an environment passes.
  expect([...document.querySelectorAll('h2')].map((heading) => heading.textContent)).toContain('Trace audit');
  expect(pageText()).not.toMatch(/\bQA\b/);

  await click(button('Run checks'));
  await click(button('Step 3'));
  expect(onSelect.mock.calls).toEqual([[2]]);
  // The trace on this page has four steps.
  await click(button('Step 9'));
  expect(onSelect.mock.calls).toEqual([[2]]);
});

test("a verifier's long output and long log each open in pages of their own", async () => {
  const trace = detail('long', {});
  trace.trace.result = result({ output: LONG_RUN, stderr: LONG_RUN });
  await render(<GradeTab detail={trace} onSelect={() => {}} />);
  expect(document.querySelector('nav')).toBeNull();

  for (let nth = 0; nth < 2; nth += 1) await click(button('Show all 1,201 lines'));
  expect([...document.querySelectorAll('nav')].map((pager) => pager.getAttribute('aria-label'))).toEqual([
    'verifier output pages',
    'verifier log pages',
  ]);
});
