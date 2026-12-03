'use client';

import { useEffect, useRef } from 'react';

/** How long after the first key of a two-key shortcut the second key still counts. */
export const CHORD_WINDOW_MS = 1000;

/** True when the key press went to a text field, so shortcuts stay out of the way. */
export function isTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName);
}

/** True for Space on a button or a summary: the key presses that control, so no shortcut also runs. */
const pressesControl = (event: KeyboardEvent): boolean =>
  event.key === ' ' && event.target instanceof Element && event.target.closest('button, summary') !== null;

/**
 * Run `handler` when `key` is pressed outside text fields and without modifiers, unless the
 * focused control already used the key (arrows on a tab row or a tree move there, not here too).
 * `key` may be a two-key sequence such as "g r" (second key within a second); " " is the Space key.
 */
export function useHotkey(key: string, handler: () => void, enabled = true): void {
  const latest = useRef(handler);
  latest.current = handler;

  useEffect(() => {
    if (!enabled) return;
    const [first, second] = key === ' ' ? [key] : key.split(' ');
    let armedAt = 0;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey || isTyping(event.target))
        return;
      if (!second) {
        if (event.key !== first || pressesControl(event)) return;
        event.preventDefault();
        latest.current();
        return;
      }
      if (event.key === first) {
        armedAt = Date.now();
      } else if (event.key === second && Date.now() - armedAt < CHORD_WINDOW_MS) {
        armedAt = 0;
        event.preventDefault();
        latest.current();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [key, enabled]);
}
