/** Stand-ins for the server and the browser where a screenshot shows, and how a test reads the mark on it. */

import { spyOn } from 'bun:test';
import { act } from 'react';

/** The server's answer with a screenshot. */
export const png = () => new Response(new Blob(['png'], { type: 'image/png' }));
/** Its answer for a frame whose file is gone. */
export const missing = () => Response.json({ detail: 'Screenshot file is missing' }, { status: 404 });

/**
 * Stand in for the browser's object URLs until `cleanup`: they come as blob:shot-1, blob:shot-2
 * and so on. Returns the ones let go of, in order.
 */
export function fakeObjectUrls(): string[] {
  let created = 0;
  const revoked: string[] = [];
  spyOn(URL, 'createObjectURL').mockImplementation(() => `blob:shot-${++created}`);
  spyOn(URL, 'revokeObjectURL').mockImplementation((url: string) => {
    revoked.push(url);
  });
  return revoked;
}

/** Fire the load of `img`, as the browser does once it has decoded a screenshot `width` by `height` pixels. */
export async function loadImage(img: Element | null, width: number, height: number) {
  if (!img) throw new Error('no image to load');
  Object.defineProperties(img, { naturalWidth: { value: width }, naturalHeight: { value: height } });
  await act(async () => {
    img.dispatchEvent(new Event('load'));
  });
}

/** What is drawn over the frame for an action, if anything is. */
export const overlay = () => document.querySelector('[data-mark]');
/** The kind of mark drawn over the frame, or null when nothing is. */
export const mark = () => overlay()?.getAttribute('data-mark') ?? null;
