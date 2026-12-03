import { afterEach, beforeEach, expect, test } from 'bun:test';
import { alerts, cleanup, fakeFetch, pageText, render, settle } from '@/test/dom';
import { fakeObjectUrls, loadImage, mark, missing, png } from '@/test/screenshots';
import { action } from '@/test/traces';
import { ScreenshotViewer } from './screenshot-viewer';

afterEach(cleanup);

let revoked: string[];
beforeEach(() => {
  revoked = fakeObjectUrls();
});

const shotPath = (index: number, episode = 'ep') => `/episodes/${episode}/frames/${index}/screenshot`;

/** The viewer for frame `index` of episode `episode`, marking where its click points. */
const viewer = (index: number, episode = 'ep') => (
  <ScreenshotViewer
    path={shotPath(index, episode)}
    alt={`Screen at step ${index}`}
    point={{ x: 50, y: 25 }}
  />
);

// These read attributes, not elements, so a failed assertion prints a word and not the whole page.
/** Every image on screen, as "its name = its source". */
const images = () =>
  [...document.querySelectorAll('img')].map((img) => `${img.alt} = ${img.getAttribute('src')}`);

/** Fire the step's image load, as the browser does once it has decoded a 100 by 50 screenshot. */
const decode = (step: number) =>
  loadImage(document.querySelector(`img[alt="Screen at step ${step}"]`), 100, 50);

test("a new frame waits for its own screenshot, never showing the previous one's", async () => {
  const held = fakeFetch();
  const { rerender } = await render(viewer(0));
  expect(held[0].url).toBe('/api/episodes/ep/frames/0/screenshot');
  await held[0].reply(png());
  expect(images()).toEqual(['Screen at step 0 = blob:shot-1']);
  expect(mark()).toBeNull();
  await decode(0);
  expect(mark()).toBe('point');

  await rerender(viewer(1));
  await settle();
  expect(images()).toEqual([]);
  expect(pageText()).toContain('Loading screenshot');
  expect(mark()).toBeNull();
  // Kept in case this frame fails to load, and let go once it has loaded.
  expect(revoked).toEqual([]);

  await held[1].reply(png());
  expect(images()).toEqual(['Screen at step 1 = blob:shot-2']);
  expect(revoked).toEqual(['blob:shot-1']);
  expect(mark()).toBeNull();
  await decode(1);
  expect(mark()).toBe('point');

  cleanup();
  expect(revoked).toEqual(['blob:shot-1', 'blob:shot-2']);
});

test('the same step of another episode loads its own screenshot', async () => {
  const held = fakeFetch();
  const { rerender } = await render(viewer(0));
  await held[0].reply(png());
  await decode(0);

  await rerender(viewer(0, 'other'));
  await settle();
  expect(held[1].url).toBe('/api/episodes/other/frames/0/screenshot');
  expect(images()).toEqual([]);
  expect(pageText()).toContain('Loading screenshot');
  expect(mark()).toBeNull();
});

test('a screenshot that fails to load shows why, with no image or marker', async () => {
  fakeFetch(missing);
  await render(viewer(0));
  await settle();
  expect(pageText()).toContain('Could not load the screenshot: Screenshot file is missing');
  expect(images()).toEqual([]);
  expect(mark()).toBeNull();
});

test('a frame that fails to load leaves the last one that loaded on screen, with the reason beside it', async () => {
  const held = fakeFetch();
  const { rerender } = await render(viewer(0));
  await held[0].reply(png());
  await decode(0);

  await rerender(viewer(1));
  await held[1].reply(missing());
  // Still named as the step it shows, not the one that failed.
  expect(images()).toEqual(['Screen at step 0 = blob:shot-1']);
  expect(alerts()).toHaveLength(1);
  expect(alerts()[0]).toContain('Could not load the screenshot: Screenshot file is missing');
  expect(alerts()[0]).toContain('showing the last frame that loaded');
  // Step 1's click is never drawn on step 0's screen.
  expect(mark()).toBeNull();
  expect(revoked).toEqual([]);

  await rerender(viewer(2));
  await held[2].reply(png());
  expect(images()).toEqual(['Screen at step 2 = blob:shot-2']);
  expect(alerts()).toEqual([]);
  expect(revoked).toEqual(['blob:shot-1']);

  // The frame that failed is asked for again, and loads instead of repeating its old error.
  await rerender(viewer(1));
  await settle();
  expect(alerts()).toEqual([]);
  expect(pageText()).toContain('Loading screenshot');
  await held[3].reply(png());
  expect(images()).toEqual(['Screen at step 1 = blob:shot-3']);
});

test('going back to the frame still on hand shows it without asking for it again', async () => {
  const held = fakeFetch();
  const { rerender } = await render(viewer(0));
  await held[0].reply(png());
  await decode(0);

  await rerender(viewer(1));
  await rerender(viewer(0));
  await settle();
  expect(held.map((request) => request.url)).toEqual([shotPath(0), shotPath(1)].map((path) => `/api${path}`));
  expect(images()).toEqual(['Screen at step 0 = blob:shot-1']);
  expect(revoked).toEqual([]);
});

test('a frame with no screenshot says so in one line', async () => {
  const held = fakeFetch();
  await render(<ScreenshotViewer path={null} alt="Screen at step 3" />);
  expect(pageText()).toBe('No screenshot at this step');
  expect(document.querySelectorAll('img, svg')).toHaveLength(0);
  expect(held).toHaveLength(0);
});

test('the action taken from a frame is drawn in the pixels of its screenshot', async () => {
  const held = fakeFetch();
  const drag = action({ action_type: 'drag', x: 10, y: 20, to_x: 90, to_y: 40 });
  const { rerender } = await render(
    <ScreenshotViewer path={shotPath(0)} alt="Screen at step 0" action={drag} />,
  );
  await held[0].reply(png());
  expect(mark()).toBeNull();
  await decode(0);
  expect(mark()).toBe('drag');
  expect(document.querySelector('[data-mark] svg')?.getAttribute('viewBox')).toBe('0 0 100 50');
  expect(document.querySelector('[data-mark] polygon')?.getAttribute('points')).toStartWith('90,40 ');

  // An action that did nothing on the screen draws nothing.
  await rerender(
    <ScreenshotViewer path={shotPath(0)} alt="Screen at step 0" action={action({ action_type: 'done' })} />,
  );
  expect(mark()).toBeNull();
});

test('a frame held to a height narrows to keep its shape, with its mark in the same box as the image', async () => {
  const held = fakeFetch();
  const { rerender } = await render(
    <ScreenshotViewer path={shotPath(0)} alt="Screen at step 0" point={{ x: 50, y: 25 }} maxHeight="20rem" />,
  );
  await held[0].reply(png());
  await decode(0);
  const box = () => document.querySelector('[data-mark]')?.parentElement;
  // 100 by 50 is twice as wide as it is tall, so it is at most twice as wide as the height it may have.
  expect(box()?.getAttribute('style')).toContain('aspect-ratio: 100 / 50');
  expect(box()?.getAttribute('style')).toContain('max-width: calc(20rem * 2)');
  expect(box()?.querySelector('img')?.alt).toBe('Screen at step 0');

  // With no height to keep to, it takes the whole width.
  await rerender(viewer(0));
  expect(box()?.getAttribute('style')).not.toContain('max-width');
});
