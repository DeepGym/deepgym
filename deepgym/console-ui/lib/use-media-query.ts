'use client';

import { useCallback, useSyncExternalStore } from 'react';

/**
 * Whether the window matches a CSS media query, kept current as the window changes. For what a
 * class cannot do, like where a part is rendered. `onServer` is the answer until the page is in
 * the browser.
 */
export function useMediaQuery(query: string, onServer = false): boolean {
  // One listener per query: a new function each render would take it off and put it back on.
  const subscribe = useCallback(
    (onChange: () => void) => {
      const media = window.matchMedia(query);
      media.addEventListener('change', onChange);
      return () => media.removeEventListener('change', onChange);
    },
    [query],
  );
  return useSyncExternalStore(
    subscribe,
    () => window.matchMedia(query).matches,
    () => onServer,
  );
}
