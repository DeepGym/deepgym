import { afterEach, expect, mock, test } from 'bun:test';
import type { TraceQA } from '@/lib/types';
import { button, checkCells, cleanup, click, fakeFetch, pageText, render } from '@/test/dom';
import { finding } from '@/test/trace-audit';
import { check, detail, result, UNJUDGED } from '@/test/traces';
import { GradeTab } from './grade-tab';

afterEach(cleanup);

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

test('a trace still without an end event shows no verdict, score or reason of its own', async () => {
  const trace = detail('live', {
    ...UNJUDGED,
    status: 'incomplete',
    error_type: null,
    finished_at: null,
    duration_ms: null,
  });
  await render(<GradeTab detail={trace} onSelect={() => {}} />);

  expect(says('no verdict')).toBe(true);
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
  expect(pageText()).toContain('Checks: 1 of 3 failed');
  expect(checkCells().map((item) => item.textContent)).toEqual([
    'failrow_added',
    'passtitle_set',
    'passsaved_to_disk',
  ]);
  expect(document.querySelectorAll('ul[aria-label="Reward components"] li')).toHaveLength(2);
  expect(pageText()).toContain('Verifier output1 of 3 checks failed');
  expect(pageText()).toContain('Verifier stderrwarning: slow display');

  // A check opens in place, under the grid.
  await click(checkCells()[0]);
  expect(document.querySelector('ul[aria-label="Checks"]')?.nextElementSibling?.textContent).toContain(
    'Expectednot reported',
  );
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
