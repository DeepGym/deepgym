import { afterEach, beforeEach, expect, test } from 'bun:test';
import { cleanup, press } from '@/test/dom';
import { frame, open, scrollStrip, setUp, tearDown, thumbs, thumbsInView } from '@/test/screen-tab';
import { action, cua, shot, step } from '@/test/traces';

let revoked: string[];
beforeEach(() => {
  revoked = setUp();
});
afterEach(tearDown);

const shotUrl = (frame: number, id = 'cua') => `/api/traces/${id}/steps/${frame}/screenshot`;
/** The requests for the frames in `frames`, in the order a test sorts what was asked for. */
const urls = (frames: number[]) => frames.map((shown) => shotUrl(shown)).toSorted();
/** The steps whose thumbs hold a screenshot. */
const loaded = () => thumbs().flatMap((item) => (item.querySelector('img') ? [item.dataset.step] : []));

test('a long trace opens with one request for each thumb in view and the frames beside the one shown, not one per frame', async () => {
  const steps = Array.from({ length: 600 }, (_, at) =>
    step(at + 1, { action: action({ action_type: 'click', x: 1, y: 1 }), observation: shot('cua', at + 1) }),
  );
  thumbsInView((shown) => shown < 8);
  const requested = await open(cua({ steps: 600 }, steps));

  expect(thumbs()).toHaveLength(600);
  // The frame shown and the one after it are among the seven in view, each asked for once; the
  // screen at the start is fetched ahead, for the Before side.
  expect(requested.toSorted()).toEqual(urls([0, 1, 2, 3, 4, 5, 6, 7]));
  expect(loaded()).toHaveLength(7);
  cleanup();

  // With no thumb in view yet, only the frame shown and the ones either side of it are asked for.
  thumbsInView(() => false);
  expect((await open(cua({ steps: 600 }, steps))).toSorted()).toEqual(urls([0, 1, 2]));
});

test('a step shows the frame fetched ahead with no new request for it, and lets go of the frames left behind', async () => {
  thumbsInView(() => false);
  const requested = await open(cua());
  expect(requested.toSorted()).toEqual(urls([0, 1, 2]));

  await press('ArrowRight');
  expect(frame()?.alt).toBe('Screen after step 2');
  // Only the frame after the new one is asked for: the new one was on hand.
  expect(requested.toSorted()).toEqual(urls([0, 1, 2, 3]));
  // The start is two frames back now, and let go of. The frame before the one shown stays for a step back.
  expect(revoked).toHaveLength(1);

  await press('ArrowLeft');
  expect(frame()?.alt).toBe('Screen after step 1');
  expect(requested.filter((url) => url === shotUrl(1))).toHaveLength(1);
});

test('a thumb holds its screenshot only while the strip has it in view', async () => {
  thumbsInView((shown) => shown === 5);
  const requested = await open(cua());
  expect(requested.toSorted()).toEqual(urls([0, 1, 2, 5]));
  expect(loaded()).toEqual(['5']);

  await scrollStrip((shown) => shown === 6);
  expect(loaded()).toEqual(['6']);
  expect(requested.at(-1)).toBe(shotUrl(6));
  // The thumb that left let go of its screen.
  expect(revoked).toHaveLength(1);
});
