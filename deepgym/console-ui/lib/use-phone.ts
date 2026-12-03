'use client';

import { useMediaQuery } from './use-media-query';

/** Tailwind's `md`: from here up the sidebar shows; below it a bar stands in for it. */
const DESKTOP = '(min-width: 48rem)';

/**
 * Whether the window is a phone's: narrower than `md`, where the `max-md:` classes apply. For what
 * a class cannot do, like where a part is rendered. It is false until the page is in the browser.
 */
export function usePhone(): boolean {
  return !useMediaQuery(DESKTOP, true);
}
