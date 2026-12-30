import { afterEach, expect, test } from 'bun:test';
import { cleanup, click, render } from '@/test/dom';
import { detail, step } from '@/test/traces';
import { StepTab } from './step-tab';

afterEach(cleanup);

/** Opens the raw JSON of a step that has only an error, so that nothing else on the page folds. */
const open = () => click(document.querySelector('summary'));

test('a raw JSON that fits is one block, without line numbers', async () => {
  const short = step(1, { error: 'Timed out' });
  await render(<StepTab detail={detail('t', {}, [short])} selected={0} />);
  await open();

  const lines = JSON.stringify(short, null, 2).split('\n');
  expect(document.querySelector('figure')?.textContent).toBe(['step 1', ...lines].join(''));
});

test('a very long raw JSON opens in pages, and that of the next step at a page of its own', async () => {
  const steps = [1, 2].map((index) => step(index, { error: 'x'.repeat(1_200_000) }));
  const page = () => document.querySelector('nav [aria-current="page"]')?.textContent;
  const label = () => document.querySelector('nav')?.getAttribute('aria-label');
  const { rerender } = await render(<StepTab detail={detail('t', {}, steps)} selected={0} />);
  await open();
  await click(document.querySelector('nav [data-page="1"]'));
  expect([label(), page()]).toEqual(['step 1 pages', '1']);

  await rerender(<StepTab detail={detail('t', {}, steps)} selected={1} />);

  expect([label(), page()]).toEqual(['step 2 pages', '5']);
});
