import { type RefObject, useEffect, useLayoutEffect, useRef } from 'react';

/**
 * Follows the end of a list that is still being written, as the tail of a log does: a reader who
 * is at the end stays there as rows arrive, and one who scrolled up is never pulled back. Returns
 * the ref of the mark to put after the last row.
 */
export function useFollowEnd(live: boolean): RefObject<HTMLSpanElement | null> {
  const end = useRef<HTMLSpanElement>(null);
  // A list still being written opens at its newest row.
  const atEnd = useRef(live);

  // From then on the reader is at the end while the mark after the last row is in view.
  useEffect(() => {
    const mark = end.current;
    if (!live || !mark) return;
    const observer = new IntersectionObserver((entries) => {
      for (const entry of entries) atEnd.current = entry.isIntersecting;
    });
    observer.observe(mark);
    return () => {
      observer.disconnect();
      atEnd.current = false;
    };
  }, [live]);

  // After every render, before the browser sees it: keep the end in view for a reader who was
  // there. It moves nothing unless this render grew the page.
  useLayoutEffect(() => {
    if (atEnd.current) end.current?.scrollIntoView({ block: 'nearest' });
  });

  return end;
}
