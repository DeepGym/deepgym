import { useEffect, useRef } from 'react';
import { scrollToShow } from '@/lib/timeline';
import { followPick, keepInView } from './picked-row';

/** What a box is measured and scrolled by along each way it can scroll. */
const WAYS = {
  down: { offset: 'scrollTop', room: 'clientHeight', edge: 'top', length: 'offsetHeight' },
  across: { offset: 'scrollLeft', room: 'clientWidth', edge: 'left', length: 'offsetWidth' },
} as const;

/**
 * A box of steps that scrolls `way`: the selected step is kept in view, and takes the focus when
 * another step of the box had it. `stepIndex` is that step's 1-based index, as its `data-step`
 * has it. Returns the ref to give the box.
 */
export function useStepScroll<Box extends HTMLElement>(
  stepIndex: number | undefined,
  way: keyof typeof WAYS,
) {
  const scroller = useRef<Box>(null);

  useEffect(() => {
    const box = scroller.current;
    const step = box?.querySelector<HTMLElement>(`[data-step="${stepIndex}"]`);
    if (!box || !step) return;
    const { offset, room, edge, length } = WAYS[way];
    const stop = keepInView(box, offset, () => {
      // Measured from the box itself: a step's offset parent is the pane, not the box.
      const start = step.getBoundingClientRect()[edge] - box.getBoundingClientRect()[edge] + box[offset];
      return scrollToShow(box[offset], box[room], start, step[length]);
    });
    followPick(box, '[data-step]', step);
    return stop;
  }, [stepIndex, way]);

  return scroller;
}
