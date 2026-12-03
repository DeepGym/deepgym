/** The Screen tab of a trace on a real stepper, with a filmstrip whose thumbs a test puts in view. */

import { ScreenTab } from '@/components/traces/screen-tab';
import type { TraceDetail } from '@/lib/types';
import { useStepper } from '@/lib/use-stepper';
import { cleanup, fakeFetch, render, settle } from './dom';
import { fakeInView, realInView, scrollInView, stepOf } from './in-view';
import { fakeObjectUrls, missing, png } from './screenshots';

/** Say which thumbs the filmstrip has in view when the tab opens, by the step each is the screen of. */
export function thumbsInView(shows: (step: number) => boolean) {
  fakeInView((target) => shows(stepOf(target)));
}

/** Scroll the filmstrip, so that it has in view the thumbs `shows` says. */
export const scrollStrip = (shows: (step: number) => boolean) =>
  scrollInView((target) => shows(stepOf(target)));

/**
 * Start a test of the tab: every thumb in view, and object URLs to count. Returns the URLs let go
 * of, in order.
 */
export function setUp(): string[] {
  fakeInView();
  return fakeObjectUrls();
}

/** End it: `cleanup`, and the browser's own observer back. */
export function tearDown() {
  cleanup();
  realInView();
}

/** The tab on a real stepper, with the selected step's position beside it. */
function Screen({ trace }: { trace: TraceDetail }) {
  const stepper = useStepper(trace.trace.steps.length);
  return (
    <>
      <output>{stepper.index}</output>
      <ScreenTab detail={trace} stepper={stepper} />
    </>
  );
}

/** Open the tab on `trace`. Every screenshot loads, except those of the frames in `failing`. */
export async function open(trace: TraceDetail, failing: number[] = []) {
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    const asked = Number(url.match(/steps\/(\d+)\/screenshot$/)?.[1]);
    return failing.includes(asked) ? missing() : png();
  });
  await render(<Screen trace={trace} />);
  await settle();
  return requested;
}

/** Position of the selected step. */
export const position = () => Number(document.querySelector('output')?.textContent);
/** The frame on screen (the filmstrip's thumbnails have no name). */
export const frame = () => document.querySelector<HTMLImageElement>('img[alt^="Screen"]');
/** The filmstrip's thumbs, in order. */
export const thumbs = () => [
  ...document.querySelectorAll<HTMLElement>('fieldset[aria-label="Filmstrip"] button'),
];
/** The thumb of the screen step `index` left. */
export const thumb = (index: number) =>
  document.querySelector<HTMLElement>(`fieldset[aria-label="Filmstrip"] [data-step="${index}"]`);
