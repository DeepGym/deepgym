'use client';

import { useInView } from '@/components/replay/use-in-view';
import { useScreenshot } from '@/components/replay/use-screenshot';
import { cx } from '@/utils/cx';

/** The box a step's screen is shown in: the shape of a screen, whether or not it holds one yet. */
const BOX =
  'flex aspect-4/3 w-full items-center justify-center overflow-hidden rounded-sm border border-separator-border bg-background-secondary-default text-caption-1-medium text-text-tertiary';

/** The screenshot at `path`, or a word for it while it loads and when it failed. */
function Shot({ path }: { path: string }) {
  // ponytail: a small picture scales the full-size frame down, because the screenshot route has
  // no small size. With one, only the path asked for here changes.
  const { url, error } = useScreenshot(path);
  if (error) return <span className="text-verdict-fail">failed</span>;
  // biome-ignore lint/performance/noImgElement: static export shows API screenshots as-is.
  return url ? <img src={url} alt="" className="size-full object-contain" /> : '...';
}

interface StepShotProps {
  /** API path of the screenshot (without /api); null when the step left no screen. */
  path: string | null;
  className?: string;
}

/**
 * The screen a step left, in a box that keeps its shape. The screenshot is asked for only while
 * the box is in view and let go of when it leaves, so a long trace holds the few screens on the
 * page and not one for every step. It has no name of its own: the row or cell it is in says which
 * step it is.
 */
export function StepShot({ path, className }: StepShotProps) {
  const [box, inView] = useInView<HTMLSpanElement>();
  return (
    <span ref={box} className={cx(BOX, className)}>
      {path === null ? 'no screenshot' : inView && <Shot path={path} />}
    </span>
  );
}
