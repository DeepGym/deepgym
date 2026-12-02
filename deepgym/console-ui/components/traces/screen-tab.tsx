'use client';

import { useEffect, useRef, useState } from 'react';
import {
  SegmentedControl,
  SegmentedControlItem,
} from '@/components/base/segmented-control/segmented-control';
import { actionPoint, describeAction } from '@/components/replay/describe-action';
import { ScreenshotViewer, useScreenshot } from '@/components/replay/screenshot-viewer';
import { scrollToShow } from '@/lib/timeline';
import { frameObservation, screenFrames } from '@/lib/trace';
import type { Trace } from '@/lib/types';
import { cx } from '@/utils/cx';

type View = 'before' | 'after';

/** API path of frame `frame`'s screenshot (0: the initial observation, else what that step produced). */
const shotPath = (trace: Trace, frame: number) => `/trace-files/${trace.trace_id}/steps/${frame}/screenshot`;

interface ThumbProps {
  frame: number;
  path: string;
  label: string;
  selected: boolean;
  onClick: () => void;
}

function Thumb({ frame, path, label, selected, onClick }: ThumbProps) {
  const { url, error } = useScreenshot(path);
  return (
    <button
      type="button"
      data-frame={frame}
      aria-label={`Show the screen ${label}`}
      aria-pressed={selected}
      onClick={onClick}
      className={cx(
        'flex w-28 shrink-0 cursor-pointer flex-col gap-1 rounded-xl p-1 text-start outline-none transition-colors focus-visible:ring-2 focus-visible:ring-border-focus-ring',
        selected ? 'bg-background-secondary-hover' : 'hover:bg-background-secondary-hover',
      )}
    >
      <span className="flex aspect-[4/3] items-center justify-center overflow-hidden rounded-lg border border-separator-border bg-background-secondary-default">
        {url ? (
          // biome-ignore lint/performance/noImgElement: static export shows API screenshots as-is.
          <img src={url} alt="" className="size-full object-cover" />
        ) : (
          <span
            className={cx('text-caption-2-medium', error ? 'text-text-error-primary' : 'text-text-tertiary')}
          >
            {error ? 'failed' : '...'}
          </span>
        )}
      </span>
      <span
        className={cx(
          'font-mono text-caption-2-medium',
          selected ? 'text-text-primary' : 'text-text-secondary',
        )}
      >
        {label}
      </span>
    </button>
  );
}

interface ScreenTabProps {
  trace: Trace;
  /** 0-based position of the selected step. */
  selected: number;
  onSelect: (index: number) => void;
}

/**
 * The selected step's screen: before it (with a marker where it pointed) or after it, and a
 * filmstrip of every screenshot in the trace; picking one selects the step it belongs to.
 */
export function ScreenTab({ trace, selected, onSelect }: ScreenTabProps) {
  const [view, setView] = useState<View>('before');
  const strip = useRef<HTMLFieldSetElement>(null);
  const step = trace.steps[selected];
  const frame = view === 'before' ? selected : selected + 1;
  const number = selected + 1;

  useEffect(() => {
    const box = strip.current;
    const thumb = box?.querySelector<HTMLElement>(`[data-frame="${frame}"]`);
    if (!box || !thumb) return;
    box.scrollLeft = scrollToShow(box.scrollLeft, box.clientWidth, thumb.offsetLeft, thumb.offsetWidth);
  }, [frame]);

  const pick = (shown: number) => {
    onSelect(Math.max(shown, 1) - 1);
    setView(shown === 0 ? 'before' : 'after');
  };

  return (
    <div className="flex flex-col gap-3">
      {step && (
        <div className="flex flex-wrap items-center gap-2">
          <SegmentedControl
            aria-label="Screen"
            selectedKeys={[view]}
            onSelectionChange={(keys) => setView([...keys][0] === 'after' ? 'after' : 'before')}
          >
            <SegmentedControlItem id="before">Before step {number}</SegmentedControlItem>
            <SegmentedControlItem id="after">After step {number}</SegmentedControlItem>
          </SegmentedControl>
          <span className="min-w-0 font-mono text-caption-1-medium break-all text-text-secondary">
            {describeAction(step.action)}
          </span>
        </div>
      )}
      <ScreenshotViewer
        path={frameObservation(trace, frame)?.screenshot ? shotPath(trace, frame) : null}
        alt={frame === 0 ? 'Screen at the start' : `Screen after step ${frame}`}
        point={view === 'before' && step ? actionPoint(step.action) : null}
      />
      <fieldset
        ref={strip}
        aria-label="Filmstrip"
        className="scrollbar-thin flex min-w-0 gap-1.5 overflow-x-auto pb-1"
      >
        {screenFrames(trace).map((shown) => (
          <Thumb
            key={shown}
            frame={shown}
            path={shotPath(trace, shown)}
            label={shown === 0 ? 'start' : `step ${shown}`}
            selected={shown === frame}
            onClick={() => pick(shown)}
          />
        ))}
      </fieldset>
    </div>
  );
}
