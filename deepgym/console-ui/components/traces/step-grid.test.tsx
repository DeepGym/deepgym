import { afterEach, expect, test } from 'bun:test';
import { cleanup, click, fakeFetch, press, radio, render, settle } from '@/test/dom';
import { fakeInView, realInView, scrollInView, stepOf } from '@/test/in-view';
import { fakeObjectUrls, png } from '@/test/screenshots';
import { Harness, row, rows, selectedStep } from '@/test/step-list';
import { action, cua, detail, shot, step } from '@/test/traces';

afterEach(() => {
  cleanup();
  realInView();
});

/** The sheet of screens, when the steps are laid out as one. */
const sheet = () => document.querySelector('section[aria-label="Steps"] ol[class*="grid-cols-"]');
/** The screenshots on the page, as the step each is in. */
const pictures = () => [...document.querySelectorAll('section[aria-label="Steps"] img')].map(stepOf);

/**
 * Open the steps of `trace` with every screenshot answered, `inView` saying which cells show, and
 * `kind` picked out.
 */
async function open(trace = cua(), inView?: (target: Element) => boolean, kind?: string) {
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    return png();
  });
  const revoked = fakeObjectUrls();
  fakeInView(inView);
  const page = await render(<Harness trace={trace} view="grid" kind={kind} />);
  await settle();
  return { requested, revoked, ...page };
}

test('the grid is every screen at once, each under its step number and what the step did', async () => {
  await open();

  expect(sheet()).not.toBeNull();
  expect(rows().map((cell) => cell.textContent)).toEqual([
    '1Click at (407, 179)',
    '2Type "Groceries"',
    '3Press ctrl+a',
    '4Drag from (120, 300) to (480, 340)',
    '5Scroll down by 3',
    '6Finish',
  ]);
  expect(pictures()).toEqual([1, 2, 3, 4, 5, 6]);
  expect(row(4)?.getAttribute('aria-label')).toBe('Step 4, Drag from (120, 300) to (480, 340), Screen');
  // The model's messages are the list's to show: a cell is its screen and one line of words.
  expect(document.querySelector('section[aria-label="Steps"]')?.textContent).not.toContain('Reply');
});

test('a click on a screen selects its step, and the keys move along the cells as along the rows', async () => {
  await open();
  expect(selectedStep()).toBe('1');
  expect(rows().map((cell) => cell.tabIndex)).toEqual([0, -1, -1, -1, -1, -1]);

  await click(row(4));
  expect(selectedStep()).toBe('4');
  expect(document.querySelector('section[aria-label="Steps"]')?.textContent).toContain('Step 4 of 6');

  // A key goes to what has the focus, as a browser sends it.
  row(4)?.focus();
  await press('ArrowDown', document.activeElement);
  expect(selectedStep()).toBe('5');
  expect(document.activeElement).toBe(row(5));
  await press('Home', document.activeElement);
  expect(selectedStep()).toBe('1');
  expect(document.activeElement).toBe(row(1));
});

test('the layout is a choice of the page: List puts the rows back, with the same step selected', async () => {
  await open();
  await click(row(3));

  expect(radio('Grid')?.getAttribute('aria-checked')).toBe('true');
  await click(radio('List'));
  expect(sheet()).toBeNull();
  expect(selectedStep()).toBe('3');
  // A row has the model's message; a cell does not.
  expect(row(3)?.textContent).toBe('3Press ctrl+aReply 3.');

  await click(radio('Grid'));
  expect(sheet()).not.toBeNull();
  expect(selectedStep()).toBe('3');
});

test('only the cells in view ask for their screens, so a long trace opens at once', async () => {
  const steps = Array.from({ length: 600 }, (_, position) =>
    step(position + 1, {
      action: action({ action_type: 'click', x: 10, y: 20 }),
      observation: shot('cua', position + 1),
    }),
  );
  const { requested, revoked } = await open(cua({}, steps), (target) => stepOf(target) <= 12);

  expect(rows()).toHaveLength(600);
  expect(requested).toHaveLength(12);
  expect(pictures()).toHaveLength(12);

  await scrollInView((target) => stepOf(target) > 588);
  expect(requested).toHaveLength(24);
  expect(requested.at(-1)).toBe('/api/traces/cua/steps/600/screenshot');
  // The cells that left let go of their screens.
  expect(revoked).toHaveLength(12);
  expect(pictures()).toHaveLength(12);
});

test('a step that left no screen keeps its cell, which says so: the sheet never skips a step', async () => {
  const steps = cua().trace.steps.with(1, step(2, { error: 'sandbox died', observation: null }));
  await open(cua({}, steps));

  expect(rows().map((cell) => cell.dataset.step)).toEqual(['1', '2', '3', '4', '5', '6']);
  expect(row(2)?.textContent).toBe('no screenshot2Run lsfailed');
  expect(pictures()).toEqual([1, 3, 4, 5, 6]);
});

test('a cell whose command exited with a code other than 0 says the code, quietly: it did not fail', async () => {
  await open(cua({}, cua().trace.steps.with(2, step(3, { exit_code: 2 }))));

  expect(row(3)?.textContent).toBe('no screenshot3Run lsExit code 2');
  expect(row(3)?.getAttribute('aria-label')).toBe('Step 3, Run ls, Command, exit code 2');
  expect(row(3)?.querySelector('svg, .text-verdict-fail')).toBeNull();
});

test('a picked kind grays the cells of every other kind, screen and words, and they can still be picked', async () => {
  const steps = cua().trace.steps.with(1, step(2, { observation: shot('cua', 2) }));
  await open(cua({}, steps), undefined, 'command');

  // The one command stays as it is; the five other steps lose their color (a cell's first box is
  // its screen) and their words their weight.
  const cellsWith = (selector: string, style: string) =>
    rows().flatMap((cell) =>
      cell.querySelector(selector)?.className.includes(style) ? [cell.dataset.step] : [],
    );
  expect(cellsWith('span', 'grayscale')).toEqual(['1', '3', '4', '5', '6']);
  expect(cellsWith('[title]', 'text-text-secondary')).toEqual(['1', '3', '4', '5', '6']);

  await click(row(4));
  expect(selectedStep()).toBe('4');
});

test('a trace with no screenshots has no grid to offer, whatever the address asks for', async () => {
  await open(detail('t'));

  expect(sheet()).toBeNull();
  expect(radio('Grid')).toBeUndefined();
  expect(rows()).toHaveLength(4);
  expect(row(1)?.textContent).toContain('Making the file.');
});
