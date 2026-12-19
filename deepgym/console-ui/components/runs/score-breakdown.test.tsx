import { afterEach, expect, test } from 'bun:test';
import type { RunResult } from '@/lib/types';
import { bodyRows, cleanup, click, render, rowCells } from '@/test/dom';
import { ScoreBreakdown } from './score-breakdown';

afterEach(cleanup);

const result = (fields: Partial<RunResult>): RunResult => ({
  score: 1,
  passed: true,
  output: '',
  stderr: '',
  exit_code: 0,
  execution_time_ms: 10,
  sandbox_id: 'sb-1',
  reward_components: null,
  metrics: null,
  seed: null,
  truncated: false,
  error_type: null,
  cases: null,
  isolation: null,
  has_verdict: true,
  ...fields,
});

const CASE = {
  id: 'c1',
  passed: false,
  score: 0,
  input_summary: '[1, 2]',
  expected_summary: '3',
  actual_summary: '',
  error: 'sandbox died',
  execution_time_ms: 1,
};

/** What the sandbox failure leaves behind: the placeholder 0 and fail, with what ran before it died. */
const BROKEN = result({
  score: 0,
  passed: false,
  exit_code: 2,
  error_type: 'sandbox_error',
  reward_components: { correctness: 0.25 },
  cases: [CASE],
  has_verdict: false,
});

test('a run with no verdict shows its leftovers as diagnostics, never as a failed or zero score', async () => {
  const { container } = await render(<ScoreBreakdown result={BROKEN} />);

  const text = container.textContent ?? '';
  expect(text).toContain('Verifier diagnostics');
  expect(text).toContain('Not graded');
  expect(text).toContain('correctness');
  expect(text).toContain('1 case');
  expect(text).not.toContain('Run failed');
  expect(text).not.toContain('Score breakdown');
  // No pass or fail chip, no score bar, and no per-case verdict or score: nothing here is a grade.
  expect(text).not.toMatch(/pass|fail/i);
  expect(text).not.toContain('0.00');
  expect(text).toContain('sandbox died');
  // Not announced as an error either: the run summary already says why there is no verdict.
  expect(container.querySelector('[role="alert"]')).toBeNull();
  expect(container.querySelector('button[aria-expanded]')?.getAttribute('aria-expanded')).toBe('false');
});

test('a judged failure still says it failed and opens its cases', async () => {
  const { container } = await render(
    <ScoreBreakdown result={result({ score: 0, passed: false, cases: [CASE] })} />,
  );

  const text = container.textContent ?? '';
  expect(text).toContain('Score breakdown');
  expect(container.querySelector('[role="alert"]')?.textContent).toBe('Run failed: 0 of 1 case passed');
  expect(container.querySelector('button[aria-expanded]')?.getAttribute('aria-expanded')).toBe('true');
});

/** 25 cases, the first `passing` of them right, as a verifier reports them. */
const cases = (passing: number) =>
  Array.from({ length: 25 }, (_, index) => ({
    ...CASE,
    id: `test_${index}`,
    passed: index < passing,
    score: index < passing ? 1 : 0,
    error: null,
  }));

test('a wrong answer says how many cases passed and why the score is zero, with no second score', async () => {
  // A gym that pays only when every case passes: 8 of 25 right, and the verifier's score is 0.
  const { container } = await render(
    <ScoreBreakdown result={result({ score: 0, passed: false, cases: cases(8) })} />,
  );

  expect(container.querySelector('[role="alert"]')?.textContent).toBe(
    'Run failed: 8 of 25 cases passed. The verifier gave no credit for the 8 that passed, so the score is 0.00.',
  );
  // The cases row counts what passed. It never averages the cases into a number beside the score,
  // and has no count of failures to be read as the passes.
  expect(container.querySelector('button[aria-expanded]')?.textContent).toBe('cases8 of 25 cases passed');
  expect(container.textContent).not.toContain('0.32');
});

test('a score that gives part credit, or a run with no case right, needs no reason for its score', async () => {
  const part = await render(
    <ScoreBreakdown result={result({ score: 0.32, passed: false, cases: cases(8) })} />,
  );
  expect(part.container.querySelector('[role="alert"]')?.textContent).toBe(
    'Run failed: 8 of 25 cases passed',
  );
  cleanup();

  const none = await render(<ScoreBreakdown result={result({ score: 0, passed: false, cases: cases(0) })} />);
  expect(none.container.querySelector('[role="alert"]')?.textContent).toBe(
    'Run failed: 0 of 25 cases passed',
  );
  cleanup();

  const all = await render(<ScoreBreakdown result={result({ score: 1, passed: true, cases: cases(25) })} />);
  expect(all.container.querySelector('[role="status"]')?.textContent).toBe(
    'Run passed: 25 of 25 cases passed',
  );
});

test('in a run that passed at 1.00 a case that did not pass reads not scored; below 1.00 or failed, it fails', async () => {
  /** Each row's verdict and score, failures first. */
  const verdicts = () =>
    bodyRows().map((row) => {
      const [, verdict, , , score] = rowCells(row);
      return `${verdict.textContent} ${score.textContent}`;
    });
  await render(<ScoreBreakdown result={result({ score: 1, passed: true, cases: cases(24) })} />);
  await click(document.querySelector('button[aria-expanded]'));
  expect(verdicts().slice(0, 2)).toEqual(['not scored not scored', 'pass 1.00']);
  cleanup();

  // Passed below full marks: the missed case did lower the score.
  await render(<ScoreBreakdown result={result({ score: 0.996, passed: true, cases: cases(24) })} />);
  await click(document.querySelector('button[aria-expanded]'));
  expect(verdicts().slice(0, 2)).toEqual(['fail 0.00', 'pass 1.00']);
  expect(document.body.textContent).not.toContain('not scored');
  cleanup();

  await render(<ScoreBreakdown result={result({ score: 1, passed: false, cases: cases(24) })} />);
  expect(verdicts().slice(0, 2)).toEqual(['fail 0.00', 'pass 1.00']);
  expect(document.body.textContent).not.toContain('not scored');
});
