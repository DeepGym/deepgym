import { afterEach, expect, test } from 'bun:test';
import { cleanup, render } from '@/test/dom';
import { GLOSSARY, renderExplained, tipOnFocus } from '@/test/glossary';
import { ErrorTypes, ScoreDistribution } from './run-stats';

afterEach(cleanup);

test('every error type is listed, however many there are', async () => {
  const errorTypes = Array.from({ length: 9 }, (_, index) => ({
    error_type: `error_${index}`,
    count: 9 - index,
  }));
  const { container } = await render(<ErrorTypes errorTypes={errorTypes} />);

  const rows = [...container.querySelectorAll('[aria-label="Error types"] li')];
  expect(rows.map((row) => row.querySelector('span')?.textContent)).toEqual(
    errorTypes.map((item) => item.error_type),
  );
  expect(container.textContent).not.toContain('more');
});

test("an error type's tooltip says what it means for runs with a verdict and without, as its count holds both", async () => {
  await renderExplained(
    <ErrorTypes
      errorTypes={[
        { error_type: 'solution_error', count: 2 },
        { error_type: 'timeout', count: 1 },
      ]}
    />,
  );
  const { solution_error, timeout } = GLOSSARY.error_types;

  expect(await tipOnFocus('solution_error')).toBe(
    `solution_error: With a verdict: ${solution_error.verdict} Without one: ${solution_error.no_verdict}`,
  );
  expect(await tipOnFocus('timeout')).toBe(`timeout: ${timeout.no_verdict}`);
});

test('a window with no errors or no judged run is one line each, not an empty panel', async () => {
  const { container } = await render(
    <>
      <ErrorTypes errorTypes={[]} />
      <ScoreDistribution bins={Array<number>(10).fill(0)} />
    </>,
  );

  expect(container.textContent).toContain('No errors in this window');
  expect(container.textContent).toContain('No judged runs in this window');
  expect(container.querySelector('svg')).toBeNull();
});

test('the score chart names its scale from end to end: the last bar ends at 1.0', async () => {
  // Five runs scored 1.0: their bar is the last one, and the scale must reach it.
  const { container } = await render(<ScoreDistribution bins={[0, 0, 1, 0, 0, 0, 0, 0, 0, 5]} />);

  const scale = container.querySelector('.justify-between');
  expect([...(scale?.children ?? [])].map((edge) => edge.textContent)).toEqual([
    '0.0',
    '0.2',
    '0.4',
    '0.6',
    '0.8',
    '1.0',
  ]);
});
