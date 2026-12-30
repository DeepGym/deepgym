import { afterEach, expect, test } from 'bun:test';
import { button, cleanup, click, fakeClipboard, nameAccount, render } from '@/test/dom';
import { LONG_RUN, testRun } from '@/test/long-text';
import { ExpandableText } from './expandable-text';

afterEach(cleanup);

/** The text where it is one paragraph: folded, or whole. */
const paragraph = () => document.querySelector('p.whitespace-pre-wrap')?.textContent ?? '';
const pager = () => document.querySelector('nav')?.getAttribute('aria-label');
const lines = () => [...document.querySelectorAll('.ui-codec__text')].map((line) => line.textContent);
const labelled = (label: string) => document.querySelector(`button[aria-label="${label}"]`);

test('a folded text has on the page what its lines can show, not all of it', async () => {
  await render(<ExpandableText text={LONG_RUN} mono />);

  expect(paragraph()).toHaveLength(20_000);
  expect(LONG_RUN.startsWith(paragraph())).toBe(true);
  expect(button('Show all 1,201 lines')).toBeTruthy();
});

test('one too long for the page opens at its last page, copies whole and folds again', async () => {
  const copied = fakeClipboard();
  await render(<ExpandableText text={LONG_RUN} mono name="verifier output" />);

  await click(button('Show all 1,201 lines'));
  expect(lines().at(-1)).toBe('1 failed');
  expect(pager()).toBe('verifier output pages');
  await click(labelled('Page 1'));
  expect(lines()[0]).toStartWith('test_row_1 PASSED');
  await click(labelled('Copy all lines'));
  expect(copied.mock.calls[0][0] === LONG_RUN).toBe(true);

  await click(button('Show less'));
  expect(pager()).toBeUndefined();
  expect(paragraph()).toHaveLength(20_000);
});

test('the next text in its place opens at its own last page', async () => {
  const { rerender } = await render(<ExpandableText text={LONG_RUN} mono />);
  await click(button('Show all 1,201 lines'));
  await click(labelled('Page 1'));

  await rerender(<ExpandableText text={testRun(1_300, 1_000)} mono />);

  expect(lines().at(-1)).toBe('1 failed');
});

test('any other opens whole, as one paragraph', async () => {
  const text = testRun(300);
  await render(<ExpandableText text={text} mono />);
  await click(button('Show all 301 lines'));

  expect(paragraph()).toBe(text);
  expect(document.querySelector('figure')).toBeNull();
});

test('no piece of a home folder is left where a folded text is cut', async () => {
  nameAccount('/Users/ann/lee', 'annlee');
  // Character 20,000 of it is the last of "/Users/ann".
  await render(<ExpandableText text={'in /Users/ann/lee/work '.repeat(2_000)} />);

  expect(paragraph()).toStartWith('in ~/work in ~/work');
  expect(paragraph()).not.toMatch(/Users|ann|lee/);
});
