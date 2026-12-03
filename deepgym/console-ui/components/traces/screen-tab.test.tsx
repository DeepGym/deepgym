import { afterEach, beforeEach, expect, test } from 'bun:test';
import { alert, click, pageText, press, radio } from '@/test/dom';
import { frame, open, position, setUp, tearDown, thumb, thumbs } from '@/test/screen-tab';
import { loadImage, mark, overlay } from '@/test/screenshots';
import { action, cua, screenSteps, shot } from '@/test/traces';

beforeEach(() => {
  setUp();
});
afterEach(tearDown);

// Assertions that something is absent read a word or a flag, so a failure does not print the whole page.
const hasToggle = () => document.querySelector('[aria-label="Screen shown"]') !== null;
/** Which side of the step the toggle has picked. */
const side = () => ['After', 'Before'].find((label) => radio(label)?.getAttribute('aria-checked') === 'true');

/** Fire the frame's image load, as the browser does once it has decoded a 1024 by 768 screenshot. */
const decode = () => loadImage(frame(), 1024, 768);

test('the screen the first step left is up, with what the step did and a thumb for every step', async () => {
  const requested = await open(cua());

  expect(frame()?.alt).toBe('Screen after step 1');
  expect(pageText()).toContain('Step 1Click at (407, 179)');
  expect(side()).toBe('After');
  // A thumb is the screen a step left, under that step's number: the same number the list gives it.
  expect(thumbs().map((item) => item.textContent)).toEqual(['1', '2', '3', '4', '5', '6']);
  expect(thumbs().map((item) => item.getAttribute('aria-label'))).toEqual([
    'Step 1, Click at (407, 179), Screen',
    'Step 2, Type "Groceries", Screen',
    'Step 3, Press ctrl+a, Screen',
    'Step 4, Drag from (120, 300) to (480, 340), Screen',
    'Step 5, Scroll down by 3, Screen',
    'Step 6, Finish',
  ]);
  expect(thumbs().map((item) => item.getAttribute('aria-current'))).toEqual([
    'step',
    ...Array.from({ length: 5 }, () => null),
  ]);
  for (let index = 0; index <= 6; index += 1) {
    expect(requested).toContain(`/api/traces/cua/steps/${index}/screenshot`);
  }
});

test('the step list is the one way to move: the tab has no counter, slider or play button of its own', async () => {
  await open(cua());

  expect(document.querySelectorAll('input[type="range"]')).toHaveLength(0);
  expect(document.querySelector('button[aria-label="Play"], button[aria-label="Next step"]')).toBeNull();
  // No second count of frames beside the list's count of steps: the two were one apart.
  expect(pageText()).not.toMatch(/\d \/ \d/);
});

test("a step's action is drawn where it happened, in the pixels of whichever screen is up", async () => {
  await open(cua());
  expect(mark()).toBeNull();
  await decode();
  expect(mark()).toBe('point');
  expect(overlay()?.getAttribute('aria-hidden')).toBe('true');
  expect(overlay()?.querySelector('svg')?.getAttribute('viewBox')).toBe('0 0 1024 768');
  const ring = overlay()?.querySelector('[data-ring]');
  expect([ring?.getAttribute('cx'), ring?.getAttribute('cy')]).toEqual(['407', '179']);

  await click(radio('Before'));
  expect(frame()?.alt).toBe('Screen before step 1');
  await decode();
  expect(mark()).toBe('point');

  await click(radio('After'));
  expect(frame()?.alt).toBe('Screen after step 1');
});

test('typed text is a keycap pill with all of it, a chord its keys, a drag a vector and a scroll an arrow', async () => {
  const text = `Groceries\n${'milk, eggs, bread, '.repeat(60)}`;
  const steps = screenSteps('cua');
  steps[1] = { ...steps[1], action: action({ action_type: 'type', content: text }) };
  await open(cua({}, steps));

  await press('ArrowRight');
  await decode();
  expect(mark()).toBe('text');
  expect(overlay()?.textContent).toBe(`typed${text}`);

  await press('ArrowRight');
  await decode();
  expect(mark()).toBe('keys');
  expect(
    [...document.querySelectorAll('[data-mark] kbd [aria-hidden="true"] > span')].map(
      (key) => key.textContent,
    ),
  ).toEqual(['Ctrl', 'A']);

  await press('ArrowRight');
  await decode();
  expect(mark()).toBe('drag');
  const shaft = overlay()?.querySelector('[data-shaft]');
  expect([shaft?.getAttribute('x1'), shaft?.getAttribute('y1')]).toEqual(['120', '300']);
  expect(overlay()?.querySelector('polygon')?.getAttribute('points')).toStartWith('480,340 ');

  await press('ArrowRight');
  await decode();
  expect(mark()).toBe('scroll');
  expect(overlay()?.textContent).toBe('x3');

  // Done did nothing on the screen.
  await press('ArrowRight');
  await decode();
  expect(mark()).toBeNull();
});

test('the toggle is only there when both screens are: with one, that one is up, and a screen before says so', async () => {
  const steps = screenSteps('cua');
  // Step 2 left no screenshot, so frame 2 is missing.
  steps[1] = { ...steps[1], observation: { ...shot('cua', 2), screenshot: null } };
  const requested = await open(cua({}, steps));

  expect(hasToggle()).toBe(true);
  // The step that left no screen has no thumb; the others keep their own numbers.
  expect(thumbs().map((item) => item.textContent)).toEqual(['1', '3', '4', '5', '6']);
  expect(requested).not.toContain('/api/traces/cua/steps/2/screenshot');

  await press('ArrowRight');
  expect(hasToggle()).toBe(false);
  expect(pageText()).toContain('The screen before it: none was taken after.');
  expect(frame()?.alt).toBe('Screen before step 2');
  await decode();
  expect(mark()).toBe('text');

  // The screen after is what a reader expects, so nothing more is said of it.
  await press('ArrowRight');
  expect(hasToggle()).toBe(false);
  expect(pageText()).not.toContain('none was taken');
  expect(frame()?.alt).toBe('Screen after step 3');
});

test('a step with no screen either side says so once, in place of the frame', async () => {
  const steps = screenSteps('cua');
  for (const at of [1, 2])
    steps[at] = { ...steps[at], observation: { ...shot('cua', at + 1), screenshot: null } };
  await open(cua({}, steps));

  // Step 3 acted on the screen step 2 did not leave, and left none itself.
  await press('ArrowRight');
  await press('ArrowRight');
  expect(pageText()).toContain('Step 3Press ctrl+a');
  expect(pageText().split('No screenshot').length - 1).toBe(1);
  expect(pageText()).not.toContain('none was taken');
  expect(hasToggle()).toBe(false);
  expect(document.querySelectorAll('img[alt^="Screen"]')).toHaveLength(0);
});

test('a trace with only its start screen shows it, with no thumbs to line up and no toggle', async () => {
  await open(cua({}, []));
  expect(frame()?.alt).toBe('Screen at the start');
  expect(pageText()).toContain('Screen at the start');
  expect(document.querySelectorAll('fieldset')).toHaveLength(0);
  expect(hasToggle()).toBe(false);

  // One step that left no screenshot: the start is the screen before it.
  tearDown();
  setUp();
  const [first] = screenSteps('cua');
  await open(cua({}, [{ ...first, observation: { ...shot('cua', 1), screenshot: null } }]));
  expect(frame()?.alt).toBe('Screen before step 1');
  expect(document.querySelectorAll('fieldset')).toHaveLength(0);
});

test('a thumb selects its step and puts up the screen that step left, whichever side was up', async () => {
  await open(cua());
  await click(radio('Before'));
  expect(frame()?.alt).toBe('Screen before step 1');

  await click(thumb(4));
  expect(position()).toBe(3);
  expect(frame()?.alt).toBe('Screen after step 4');
  expect(side()).toBe('After');
  expect(pageText()).toContain('Step 4Drag from (120, 300) to (480, 340)');
  await decode();
  expect(mark()).toBe('drag');

  // The filmstrip is one tab stop, the selected step's thumb; with the focus in it, the focus follows the step.
  expect(
    thumbs()
      .filter((item) => !item.tabIndex)
      .map((item) => item.textContent),
  ).toEqual(['4']);
  thumb(4)?.focus();
  await press('ArrowRight');
  expect(document.activeElement?.textContent).toBe('5');
  await press('ArrowLeft');
  expect(document.activeElement?.textContent).toBe('4');
});

test('the side chosen stays up as the steps go by', async () => {
  await open(cua());
  await click(radio('Before'));

  await press('ArrowRight');
  expect(position()).toBe(1);
  expect(frame()?.alt).toBe('Screen before step 2');
  await press('ArrowRight');
  expect(frame()?.alt).toBe('Screen before step 3');
  expect(side()).toBe('Before');
});

test('a frame that fails to load keeps the previous one on screen, with the reason', async () => {
  await open(cua(), [2]);
  expect(frame()?.alt).toBe('Screen after step 1');

  await press('ArrowRight');
  expect(pageText()).toContain('Step 2Type "Groceries"');
  expect(frame()?.alt).toBe('Screen after step 1');
  expect(alert()?.textContent).toContain('Could not load the screenshot: Screenshot file is missing');
  expect(mark()).toBeNull();
  // Its thumb says so in place of the picture, and is not left looking as if it were loading.
  expect(thumbs().map((item) => item.textContent)).toEqual(['1', 'failed2', '3', '4', '5', '6']);
});

test('screenshots are fetched from the URLs the trace gives, wherever the server serves them', async () => {
  // Not the route the fixtures use: a page that built the path itself would ask the wrong one.
  const url = (frame: number) => `/api/files/cua/steps/${frame}/screenshot`;
  const moved = (frame: number) => ({ ...shot('cua', frame), screenshot: url(frame) });
  const trace = cua(
    {},
    screenSteps('cua').map((item) => ({ ...item, observation: moved(item.index) })),
  );
  trace.trace.initial_observation = moved(0);
  const requested = await open(trace);

  expect(new Set(requested)).toEqual(new Set(Array.from({ length: 7 }, (_, frame) => url(frame))));
  expect(frame()?.alt).toBe('Screen after step 1');
});
