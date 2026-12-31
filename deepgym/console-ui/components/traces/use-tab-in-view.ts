import { type TransitionStartFunction, useLayoutEffect, useRef, useState } from 'react';

/** The room over the tab's content: less than the gap between two cards, or the list's edge shows. */
const ROOM_PX = 8;

/**
 * Stacked, the content of the open tab starts under the step list, most of it out of sight. `show`
 * scrolls the page until it starts right under the top bar. `row` is the tab row's ref and
 * `content` the content's; side by side the content gets none, and `show` does nothing.
 *
 * `navigate` starts the transition that opens a tab. The scroll is part of the same one, so it
 * waits until a tab just picked is on the page.
 */
export function useTabInView(navigate: TransitionStartFunction) {
  const row = useRef<HTMLDivElement>(null);
  const content = useRef<HTMLDivElement>(null);
  const [asks, setAsks] = useState(0);
  // Before the browser paints, so the new content is not seen under the list first.
  useLayoutEffect(() => {
    if (!asks || !content.current) return;
    // The top bar covers the top of the page, and more of it where its facts wrap.
    const covered = row.current?.closest('header')?.offsetHeight ?? 0;
    content.current.style.scrollMarginTop = `${covered + ROOM_PX}px`;
    content.current.scrollIntoView();
  }, [asks]);
  const show = () => {
    if (content.current) navigate(() => setAsks((count) => count + 1));
  };
  return { row, content, show };
}
