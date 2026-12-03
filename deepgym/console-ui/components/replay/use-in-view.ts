'use client';

import { useCallback, useState } from 'react';

/**
 * Whether an element is in view: the first of the pair is the ref to give it, the second is true
 * while any of it shows. The window is what it is measured against, so an element that a list or a
 * strip has scrolled away counts as out of view like one below the fold. With `once` it stays true
 * from the first time any of it showed, and the element is watched no longer.
 */
export function useInView<T extends Element>({ once = false } = {}) {
  const [inView, setInView] = useState(false);
  // One function for the life of the element: handed a new one, React would watch it again on
  // every render.
  const ref = useCallback(
    (element: T) => {
      // ponytail: an observer for each element. One shared by all of them is the next step if a
      // trace of many thousands of steps ever scrolls slowly.
      const observer = new IntersectionObserver((entries) => {
        const shows = entries.at(-1)?.isIntersecting ?? false;
        setInView(shows);
        if (shows && once) observer.disconnect();
      });
      observer.observe(element);
      return () => observer.disconnect();
    },
    [once],
  );
  return [ref, inView] as const;
}
