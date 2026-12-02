'use client';

import { useSyncExternalStore } from 'react';

/** Tailwind's `md`: from here up the sidebar shows; below it a bar stands in for it. */
const DESKTOP = '(min-width: 48rem)';

function subscribe(onChange: () => void) {
  const media = window.matchMedia(DESKTOP);
  media.addEventListener('change', onChange);
  return () => media.removeEventListener('change', onChange);
}

/**
 * Whether the window is a phone's: narrower than `md`, where the `max-md:` classes apply. For what
 * a class cannot do, like where a part is rendered. It is false until the page is in the browser.
 */
export function usePhone(): boolean {
  return useSyncExternalStore(
    subscribe,
    () => !window.matchMedia(DESKTOP).matches,
    () => false,
  );
}
