import { afterEach, expect, test } from 'bun:test';
import { cleanup, render } from '@/test/dom';
import { overlay } from '@/test/screenshots';
import { ActionOverlay, arrow, scrollArrow } from './action-overlay';
import type { ActionMark } from './describe-action';

afterEach(cleanup);

/** Draw `mark` over a 1024 by 768 screenshot. */
const draw = (mark: ActionMark) => render(<ActionOverlay mark={mark} width={1024} height={768} />);
const numbers = (shape: Element | null | undefined, ...names: string[]) =>
  names.map((name) => Number(shape?.getAttribute(name)));

test('an arrow ends at its tip, with a head no longer than the arrow itself', () => {
  expect(arrow({ x: 0, y: 0 }, { x: 10, y: 0 }, 4)).toEqual({ head: '10,0 6,2 6,-2', neck: { x: 6, y: 0 } });
  expect(arrow({ x: 0, y: 0 }, { x: 0, y: 2 }, 4)).toEqual({ head: '0,2 -1,0 1,0', neck: { x: 0, y: 0 } });
  expect(arrow({ x: 5, y: 5 }, { x: 5, y: 5 }, 4)).toBeNull();
});

test('a scroll arrow runs through its point in its direction, or through the centre of the frame', () => {
  const down = { kind: 'scroll', at: { x: 512, y: 400 }, direction: 'down', amount: 3 } as const;
  expect(scrollArrow(down, 1024, 768, 30)).toEqual({
    at: { x: 512, y: 400 },
    from: { x: 512, y: 370 },
    to: { x: 512, y: 430 },
  });
  expect(scrollArrow({ ...down, at: null, direction: 'left' }, 1024, 768, 30)).toEqual({
    at: { x: 512, y: 384 },
    from: { x: 542, y: 384 },
    to: { x: 482, y: 384 },
  });
});

test('a click is a ring at its own pixel of the screenshot, hidden from assistive technology', async () => {
  await draw({ kind: 'point', at: { x: 407, y: 179 }, rings: 1, label: null });
  expect(overlay()?.getAttribute('aria-hidden')).toBe('true');
  const svg = overlay()?.querySelector('svg');
  // The screenshot's own size, so the action's coordinates need no scaling at any display size.
  expect(svg?.getAttribute('viewBox')).toBe('0 0 1024 768');
  const circles = [...(svg?.querySelectorAll('circle') ?? [])];
  expect(circles.length).toBeGreaterThan(1);
  for (const circle of circles) expect(numbers(circle, 'cx', 'cy')).toEqual([407, 179]);
  expect(svg?.querySelectorAll('[data-ring]')).toHaveLength(1);
  expect(overlay()?.textContent).toBe('');
});

test('a double click has two rings and a right click says so', async () => {
  await draw({ kind: 'point', at: { x: 407, y: 179 }, rings: 2, label: 'right' });
  expect(overlay()?.querySelectorAll('[data-ring]')).toHaveLength(2);
  expect(overlay()?.textContent).toBe('right');
});

test('a drag is a dot at its start and a line to an arrowhead at its end', async () => {
  await draw({ kind: 'drag', from: { x: 120, y: 300 }, to: { x: 480, y: 340 } });
  expect(numbers(overlay()?.querySelector('circle'), 'cx', 'cy')).toEqual([120, 300]);
  expect(numbers(overlay()?.querySelector('[data-shaft]'), 'x1', 'y1')).toEqual([120, 300]);
  expect(overlay()?.querySelector('polygon')?.getAttribute('points')).toStartWith('480,340 ');
});

test('typed text is a pill holding all of it, however long', async () => {
  const text = `Dear team,\n${'Buy milk, eggs and bread. '.repeat(80)}`;
  await draw({ kind: 'text', text });
  expect(overlay()?.querySelectorAll('svg')).toHaveLength(0);
  expect(overlay()?.textContent).toBe(`typed${text}`);
});

test('a chord is one keycap with every key, named as recorded and never as a Mac key', async () => {
  // The part draws a Mac's own glyphs on a Mac; a recorded chord is not the reader's keyboard.
  const platform = Object.getOwnPropertyDescriptor(navigator, 'platform');
  Object.defineProperty(navigator, 'platform', { value: 'MacIntel', configurable: true });
  try {
    await draw({ kind: 'keys', keys: ['ctrl', 'shift', 'n'] });
    const caps = [...document.querySelectorAll('[data-mark] kbd')];
    expect(caps).toHaveLength(1);
    expect(
      [...caps[0].querySelectorAll('[aria-hidden="true"] > span')].map((key) => key.textContent),
    ).toEqual(['Ctrl', 'Shift', 'N']);
  } finally {
    if (platform) Object.defineProperty(navigator, 'platform', platform);
    else Reflect.deleteProperty(navigator, 'platform');
  }
});

test('a scroll with no point is an arrow through the centre, with how far it went', async () => {
  await draw({ kind: 'scroll', at: null, direction: 'up', amount: 3 });
  const [x1, y1, x2, y2] = numbers(overlay()?.querySelector('[data-shaft]'), 'x1', 'y1', 'x2', 'y2');
  expect([x1, x2]).toEqual([512, 512]);
  // Up the screen: it starts below the centre and ends above it.
  expect(y1).toBeGreaterThan(384);
  expect(y2).toBeLessThan(384);
  expect(overlay()?.textContent).toBe('x3');
});
