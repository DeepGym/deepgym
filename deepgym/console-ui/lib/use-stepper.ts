'use client';

import { useEffect, useState } from 'react';
import { useHotkey } from './use-hotkey';

const PLAY_INTERVAL_MS = 900;

export interface Stepper {
  /** The current step, 0 to `last`. */
  index: number;
  last: number;
  select: (index: number) => void;
  /** Move by `delta`, clamped to the ends. */
  step: (delta: number) => void;
  playing: boolean;
  togglePlay: () => void;
}

/**
 * The current step of `count` steps, with playback: arrow keys (or h/l) step, space plays and
 * pauses, and playing stops at the last step.
 */
export function useStepper(count: number): Stepper {
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const last = count - 1;
  const step = (delta: number) => setIndex((current) => Math.min(last, Math.max(0, current + delta)));
  const togglePlay = () => setPlaying((value) => !value);

  useHotkey('ArrowRight', () => step(1));
  useHotkey('ArrowLeft', () => step(-1));
  useHotkey('l', () => step(1));
  useHotkey('h', () => step(-1));
  useHotkey(' ', togglePlay);

  useEffect(() => {
    if (!playing) return;
    if (index >= last) {
      setPlaying(false);
      return;
    }
    const timer = setTimeout(() => setIndex((current) => current + 1), PLAY_INTERVAL_MS);
    return () => clearTimeout(timer);
  }, [playing, index, last]);

  return { index, last, select: setIndex, step, playing, togglePlay };
}
