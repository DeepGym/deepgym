import { afterAll, afterEach, beforeAll, expect, spyOn, test } from 'bun:test';
import { accountHider, keepAccountOffPage, pageAccount } from '@/lib/account';
import { cleanup, click, fakeClipboard, nameAccount, pageText, render } from '@/test/dom';
import { detail, result, step } from '@/test/traces';
import { LogsTab } from './logs-tab';

afterEach(cleanup);
// The test DOM has no layout: every text is 9,000 pixels tall.
beforeAll(() => {
  Object.defineProperty(HTMLElement.prototype, 'scrollHeight', { value: 9_000, configurable: true });
});
afterAll(() => {
  Reflect.deleteProperty(HTMLElement.prototype, 'scrollHeight');
});

/** A verifier's test run: a line of `width` characters for each of `count` tests, the summary last. */
const testRun = (count: number, width = 80) =>
  [
    ...Array.from({ length: count }, (_, nth) => `test_row_${nth + 1} PASSED `.padEnd(width, '.')),
    '1 failed',
  ].join('\n');

/** Five pages of long lines, 1,201 rows in all: the rows it draws are what takes a test its time. */
const LONG = testRun(1_200, 1_000);

/** A run whose verifier printed `output`. */
const graded = (output: string, stderr = '') => ({
  ...detail('run-1', { error: 'the agent timed out' }, []).trace,
  result: result({ output, stderr }),
});

const blocks = () => [...document.querySelectorAll('figure')];
const titles = () => blocks().map((block) => block.querySelector('figcaption span')?.textContent);
/** The block that opens at the end of a long text: here the verifier's output, after the error. */
const long = () => blocks()[1];
const rows = () =>
  [...long().querySelectorAll('.ui-codec__line')].map((line) => ({
    number: Number(line.querySelector('.ui-codec__ln')?.textContent?.replaceAll('\u00a0', '')),
    text: line.querySelector('.ui-codec__text')?.textContent,
  }));
const labelled = (label: string) => document.querySelector(`button[aria-label="${label}"]`);
const scroller = () => long().querySelector('.ui-codec__scroll');

test('an ordinary log has each text whole in a block as tall as the text, with no pager', async () => {
  const output = testRun(300);
  await render(<LogsTab trace={graded(output, 'collected 301 items')} />);

  expect(titles()).toEqual(['episode error', 'final verifier output', 'final verifier stderr']);
  expect(
    rows()
      .map((row) => row.text)
      .join('\n') === output,
  ).toBe(true);
  expect(rows().at(-1)).toEqual({ number: 301, text: '1 failed' });
  expect(scroller()?.getAttribute('style')).toBeNull();
  expect(document.querySelectorAll('button[aria-label="Copy code"]')).toHaveLength(3);
  expect(document.querySelector('nav')).toBeNull();
});

test('a long text opens at its last page and says which of its lines that is, below what is short', async () => {
  // As many short lines as a long test run prints. Only the last page of them is drawn.
  const output = testRun(40_000);
  await render(<LogsTab trace={graded(output, 'collected 40,001 items')} />);

  expect(titles()).toEqual(['episode error', 'final verifier output', 'final verifier stderr']);
  expect(blocks()[0].textContent).toContain('the agent timed out');
  const shown = rows();
  expect(shown.at(-1)).toEqual({ number: 40_001, text: '1 failed' });
  const first = 40_002 - shown.length;
  expect(shown[0]).toEqual({ number: first, text: output.split('\n')[first - 1] });
  expect(pageText()).toContain(`Lines ${first.toLocaleString('en-US')} to 40,001 of 40,001`);
  expect(
    blocks().every((block) =>
      block.querySelector('.ui-codec__scroll')?.getAttribute('style')?.includes('max-height'),
    ),
  ).toBe(true);
  expect(blocks().map((block) => block.querySelector('.ui-codec__scroll')?.scrollTop)).toEqual([
    9_000, 9_000, 9_000,
  ]);
  expect(document.querySelector('nav')?.getAttribute('aria-label')).toBe('final verifier output pages');
  // Its own copy button would copy the page alone, so the short texts' blocks are the ones that have it.
  expect(document.querySelectorAll('button[aria-label="Copy code"]')).toHaveLength(2);
});

test('every line of a long text can be reached, page by page, under its own number', async () => {
  await render(<LogsTab trace={graded(LONG)} />);
  await click(labelled('Page 1'));

  const seen = rows();
  while (labelled('Next page')?.getAttribute('aria-disabled') !== 'true') {
    await click(labelled('Next page'));
    seen.push(...rows());
  }
  expect(seen.map((row) => row.text).join('\n') === LONG).toBe(true);
  expect(seen.every((row, nth) => row.number === nth + 1)).toBe(true);
});

test('a line too long for a page is named as in part on each page that has some of it', async () => {
  await render(<LogsTab trace={graded(['begin', 'x'.repeat(1_200_000), 'end'].join('\n'))} />);

  expect(pageText()).toContain('Lines 2 (in part) to 3 of 3');
  await click(labelled('Previous page'));
  expect(pageText()).toContain('Line 2 (in part) of 3');
  expect(rows().map((row) => row.number)).toEqual([2]);
  await click(labelled('Page 1'));
  expect(pageText()).toContain('Lines 1 to 2 (in part) of 3');
});

test('a page read on to opens at its top, one turned back to or the last one jumped to at its end', async () => {
  // Five pages: 75 lines of 15,000 characters, 16 on a page.
  const output = Array.from({ length: 75 }, () => 'x'.repeat(15_000)).join('\n');
  await render(<LogsTab trace={graded(output)} />);
  const tops = [scroller()?.scrollTop];
  for (const turn of ['Page 1', 'Next page', 'Previous page', 'Page 5', 'Previous page', 'Next page']) {
    await click(labelled(turn));
    tops.push(scroller()?.scrollTop);
  }

  expect(tops).toEqual([9_000, 0, 0, 9_000, 9_000, 9_000, 0]);
});

test('a text that grows while it is read stays where the reader is', async () => {
  const { rerender } = await render(<LogsTab trace={graded(LONG)} />);
  const box = scroller();
  if (!box) throw new Error('no block to scroll');
  box.scrollTop = 1_200;
  await rerender(<LogsTab trace={graded(`${LONG}\nrun again`)} />);

  expect(scroller()?.scrollTop).toBe(1_200);
  expect(rows().at(-1)).toEqual({ number: 1_202, text: 'run again' });
});

test('another run opens at its own end, not at the page the one before was left on', async () => {
  const { rerender } = await render(<LogsTab trace={graded(LONG)} />);
  await click(labelled('Page 1'));
  await rerender(<LogsTab trace={{ ...graded(LONG), trace_id: 'run-2' }} />);

  expect(rows().at(-1)?.text).toBe('1 failed');
});

test('one press copies a long text whole, another downloads it, both as recorded', async () => {
  const copied = fakeClipboard();
  const saved: { name: string; blob: Blob }[] = [];
  spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
  spyOn(URL, 'createObjectURL').mockImplementation((blob) => {
    saved.push({ name: '', blob: blob as Blob });
    return 'blob:log';
  });
  spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
    saved[0].name = this.download;
  });
  await render(<LogsTab trace={graded(LONG)} />);

  await click(labelled('Copy all lines'));
  await click(labelled('Download all lines'));

  expect(copied.mock.calls[0][0] === LONG).toBe(true);
  expect(saved[0].name).toBe('run-1-final-verifier-output.log');
  expect((await saved[0].blob.text()) === LONG).toBe(true);
});

test('no page shows a piece of a home folder that a cut went through, and the copy has it', async () => {
  nameAccount('/Users/ann/lee', 'annlee');
  const copied = fakeClipboard();
  // One line of nothing but that folder: wherever it is cut, the cut is inside a path.
  const output = 'see /Users/ann/lee/work '.repeat(60_000);
  await render(<LogsTab trace={graded(output)} />);

  await click(labelled('Page 1'));
  let shown = pageText();
  while (labelled('Next page')?.getAttribute('aria-disabled') !== 'true') {
    await click(labelled('Next page'));
    shown += pageText();
  }
  expect(shown).toContain('see ~/work see ~/work');
  expect(shown).not.toMatch(/Users|ann|lee/);
  await click(labelled('Copy all lines'));
  expect(copied.mock.calls[0][0] === output).toBe(true);
});

test('the end of a longer word that a cut left alone is not taken for the login', async () => {
  nameAccount('/Users/ann', 'ann');
  const hide = accountHider(pageAccount());
  if (!hide) throw new Error('no account named');
  const stop = keepAccountOffPage(document.body, hide);
  // The first page ends inside a "Joann", so the second begins with "ann".
  await render(<LogsTab trace={graded('Joann '.repeat(200_000))} />);
  await click(labelled('Page 2'));
  stop();

  expect(rows()[0].text?.slice(0, 10)).toBe('ann Joann ');
});

test('a log of very many texts has them in pages, and all of them in one copy', async () => {
  const copied = fakeClipboard();
  const steps = Array.from({ length: 60 }, (_, nth) =>
    step(nth + 1, { observation: null, step_verifier: { score: 0.5, details: 'd'.repeat(40_000) } }),
  );
  await render(<LogsTab trace={{ ...detail('run-1', {}, steps).trace, result: null }} />);

  expect(pageText()).toContain('Sections 1 to 12 of 60');
  expect(titles()[0]).toBe('step 1 step verifier');
  expect(pageText()).toContain('The log goes on with section 13 on the next page.');
  await click(labelled('Next page'));
  expect(pageText()).toContain('Sections 13 to 24 of 60');
  expect(titles()[0]).toBe('step 13 step verifier');
  await click(labelled('Page 5'));
  expect(titles().at(-1)).toBe('step 60 step verifier');
  expect(pageText()).not.toContain('The log goes on');

  await click(labelled('Copy all sections'));
  const text = String(copied.mock.calls[0][0]);
  expect(text.match(/^--- step \d+ step verifier ---$/gm)).toHaveLength(60);
});
