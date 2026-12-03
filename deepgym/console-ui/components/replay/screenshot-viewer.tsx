'use client';

import { AnimatePresence, motion } from 'motion/react';
import { useState } from 'react';
import { ShimmerText } from '@/components/affect/shimmer-loader';
import { EmptyState } from '@/components/ui/empty-state';
import { Notice } from '@/components/ui/notice';
import type { Action } from '@/lib/types';
import { cx } from '@/utils/cx';
import { ActionOverlay } from './action-overlay';
import { type ActionMark, actionMark, type Point } from './describe-action';
import { useScreenshot } from './use-screenshot';

interface ScreenshotViewerProps {
  /** API path of the screenshot (without /api); null when this frame has none. */
  path: string | null;
  /** Accessible name of the image, e.g. "Screen at step 3". */
  alt: string;
  /** Screen point to mark, e.g. where the action taken from this screen clicked. */
  point?: Point | null;
  /** The action taken from this screen, drawn over it in full; used instead of `point`. */
  action?: Action | null;
  /** The tallest the frame may be, as a CSS length. A frame it holds back narrows to keep its shape. */
  maxHeight?: string;
}

/**
 * A frame's screenshot, cross-faded between frames, with the action taken from it drawn over it.
 * A new frame waits for its own image, and the mark for the image it belongs to. A frame that
 * fails to load leaves the last one that loaded on screen, dimmed, with the error under it.
 */
export function ScreenshotViewer({ path, alt, point, action, maxHeight }: ScreenshotViewerProps) {
  // Natural size of the image that last loaded, by object URL: the mark needs this frame's.
  const [size, setSize] = useState<{ url: string; w: number; h: number } | null>(null);
  const { url, error, last } = useScreenshot(path, alt);

  if (path === null) return <EmptyState title="No screenshot at this step" />;

  const stale = !url && error ? last : undefined;
  const shown = url ? { url, alt } : stale;
  const mark: ActionMark | null =
    action !== undefined
      ? actionMark(action)
      : point
        ? { kind: 'point', at: point, rings: 1, label: null }
        : null;
  const [w, h] = size ? [size.w, size.h] : [4, 3];

  return (
    <div className="flex flex-col gap-2">
      {/* The stage keeps the full width, so nothing around the frame moves when its height is held back. */}
      <div className="overflow-hidden rounded-md border border-separator-border bg-background-secondary-default">
        {/*
          Exactly the image's box, which the action's mark is placed against. Held to a height,
          it is no wider than that height allows at the image's shape, and sits in the middle.
        */}
        <div
          className="relative mx-auto w-full"
          style={{
            aspectRatio: `${w} / ${h}`,
            maxWidth: maxHeight && `calc(${maxHeight} * ${w / h})`,
          }}
        >
          <AnimatePresence initial={false} mode="popLayout">
            {shown && (
              // biome-ignore lint/performance/noImgElement: static export shows API screenshots as-is; next/image can't optimise them.
              <motion.img
                key={shown.url}
                src={shown.url}
                alt={shown.alt}
                onLoad={(event) =>
                  setSize({
                    url: shown.url,
                    w: event.currentTarget.naturalWidth,
                    h: event.currentTarget.naturalHeight,
                  })
                }
                initial={{ opacity: 0 }}
                animate={{ opacity: stale ? 0.5 : 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.18 }}
                // Contained, so a frame of another shape is never stretched while its own size loads.
                className="absolute inset-0 block size-full object-contain"
              />
            )}
          </AnimatePresence>
          {!shown && (
            // Fades in late so quick loads while stepping don't flash it.
            <motion.p
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 0.3 }}
              className={cx(
                'absolute inset-0 flex items-center justify-center p-4 text-center text-body-2-regular',
                error ? 'text-verdict-fail' : 'text-text-tertiary',
              )}
            >
              {error ? (
                `Could not load the screenshot: ${error}`
              ) : (
                <ShimmerText>Loading screenshot</ShimmerText>
              )}
            </motion.p>
          )}
          {url && mark && size?.url === url && <ActionOverlay mark={mark} width={size.w} height={size.h} />}
        </div>
      </div>
      {stale && (
        <Notice tone="error" meta="showing the last frame that loaded">
          Could not load the screenshot: {error}
        </Notice>
      )}
    </div>
  );
}
