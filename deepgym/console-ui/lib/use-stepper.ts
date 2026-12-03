'use client';

import { useEffect, useState } from 'react';
import { useHotkey } from './use-hotkey';

/** How long each step shows while playing. */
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
 * The current step of `count` steps, starting at `initial`, with playback: arrow keys (or h/l)
 * step and space plays and pauses. Every step plays for one interval, the last one too, and then
 * playing stops; play from the last step starts over from the first.
 */
export function useStepper(count: number, initial = 0): Stepper {
  const last = count - 1;
  // Held to the steps there are, and to 0 while there are none: a live episode has no last step yet.
  const clamp = (index: number) => Math.max(0, Math.min(last, index));
  const [index, setIndex] = useState(() => clamp(initial));
  const [playing, setPlaying] = useState(false);
  const step = (delta: number) => setIndex((current) => clamp(current + delta));
  const togglePlay = () => {
    if (!playing && index >= last) setIndex(0);
    setPlaying(!playing);
  };

  useHotkey('ArrowRight', () => step(1));
  useHotkey('ArrowLeft', () => step(-1));
  useHotkey('l', () => step(1));
  useHotkey('h', () => step(-1));
  useHotkey(' ', togglePlay);

  useEffect(() => {
    if (!playing) return;
    const timer = setTimeout(
      () => (index >= last ? setPlaying(false) : setIndex((current) => current + 1)),
      PLAY_INTERVAL_MS,
    );
    return () => clearTimeout(timer);
  }, [playing, index, last]);

  return { index, last, select: setIndex, step, playing, togglePlay };
}
