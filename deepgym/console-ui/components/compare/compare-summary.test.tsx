import { afterEach, expect, test } from 'bun:test';
import type { CompareReport } from '@/lib/types';
import { NOTHING_COMPARED, REPORT } from '@/test/compare';
import { button, cleanup, click, render, pageText as text } from '@/test/dom';
import { GLOSSARY, renderExplained, tipOnFocus } from '@/test/glossary';
import { CompareSummary } from './compare-summary';

afterEach(cleanup);

const show = (report: CompareReport) => render(<CompareSummary report={report} />);

test('counts the tasks by how they moved, sets pass@1 of B against A and puts the paired test in words', async () => {
  await show(REPORT);

  const summary = text();
  // Four cards: pass@1 of B with its change from A, then the tasks compared, flipped and held.
  expect([...document.querySelectorAll('.metric-strip > *')].map((card) => card.textContent)).toEqual([
    'Pass@171%+7 pts vs AA 64%, B 71%',
    'Compared tasks7of 10',
    'Flipped31 improved, 1 regressed, 1 mixed',
    'Unchanged43 solved, 1 failed',
  ]);
  expect(summary).toContain(
    'Paired test over the compared tasks: B better on 2, A better on 1, 4 ties, p = 1.',
  );
  // The server sends no steps, tokens or cost for a comparison, so the page draws no column for them.
  expect(summary).not.toMatch(/steps|tokens|cost/i);
});

test('warns that the environment changed and says what else was left out, naming every task', async () => {
  await show(REPORT);

  expect(document.querySelector('[role="status"]')?.textContent).toBe(
    'The environment changed between A and B for 1 task, which is left out of every rate: group_anagrams',
  );
  const summary = text();
  expect(summary).toContain('1 task has no verdict on a side, so it is left out of every rate: house_robber');
  expect(summary).toContain(
    '1 task is compared without a check of the environment, since a run has no environment hash: valid_parentheses',
  );
  expect(summary).toContain('1 task ran only in A: matrix_spiral');
  // Nothing ran only in B and no task ran on two versions, so those notes are not drawn.
  expect(summary).not.toContain('only in B.');
  expect(summary).not.toContain('more than one version');
});

test('a long list of tasks folds behind a toggle with every name inside', async () => {
  const names = Array.from({ length: 40 }, (_, index) => `task_${index + 1}`);
  await show({ ...REPORT, only_b: names });

  const toggle = button('Show all 40 tasks');
  const folded = document.getElementById(toggle?.getAttribute('aria-controls') ?? '');
  expect(toggle?.getAttribute('aria-expanded')).toBe('false');
  // Folded, every name is in the page, out of reach of the keyboard until it is shown.
  expect(folded?.textContent).toBe(names.join(', '));
  expect(folded?.inert).toBe(true);

  await click(toggle);
  expect(button('Hide all 40 tasks')?.getAttribute('aria-expanded')).toBe('true');
  expect(folded?.inert).toBe(false);
});

test('runs with no verdict are counted by reason, apart from every rate', async () => {
  await show(REPORT);
  expect(text()).toContain(
    'Runs with no verdict, counted in no rate: A none; B 2 of 11 runs, sandbox_error 1, verifier_error 1.',
  );
  // A count is drawn in the neutral no-verdict color, never as a warning or a failure; none is quieter.
  const counted = [...document.querySelectorAll('.text-verdict-none')].map((item) => item.textContent);
  expect(counted).toEqual(['B 2 of 11 runs, sandbox_error 1, verifier_error 1']);
  const none = [...document.querySelectorAll('.text-text-tertiary')].map((item) => item.textContent);
  expect(none).toContain('A none');

  // When every run was judged the line is not drawn at all.
  cleanup();
  await show({ ...REPORT, b: { ...REPORT.b, no_verdict: {} } });
  expect(text()).not.toContain('no verdict, counted');
});

test('each reason a run has no verdict says in its tooltip what it means', async () => {
  await renderExplained(<CompareSummary report={REPORT} />);

  expect(await tipOnFocus('verifier_error')).toBe(
    `verifier_error: ${GLOSSARY.error_types.verifier_error.no_verdict}`,
  );
});

test('with nothing compared there is no rate, no test and no zero', async () => {
  await show(NOTHING_COMPARED);

  const summary = text();
  expect(summary).toContain('Pass@1-Compared tasks0of 1Flipped-Unchanged-');
  expect(summary).toContain(
    'Nothing was compared: no task has a verdict on both sides against the same environment.',
  );
  expect(summary).toContain('A 1 of 1 run, sandbox_error 1; B 1 of 1 run, sandbox_error 1.');
  expect(summary).not.toContain('Paired test');
  for (const never of ['0%', '0.00', '$0.00']) expect(summary).not.toContain(never);
});
