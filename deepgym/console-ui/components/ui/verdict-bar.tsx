import { cx } from '@/utils/cx';

/**
 * What a share stands for. "none" is no verdict or not checked: a gray hatch, never a color and
 * never 0. "pending" is not finished, whether it still runs or never will: the neutral fill.
 */
export type VerdictTone = 'pass' | 'partial' | 'fail' | 'running' | 'none' | 'pending';

const FILL: Record<VerdictTone, string> = {
  pass: 'bg-verdict-pass-solid',
  partial: 'bg-verdict-partial-solid',
  fail: 'bg-verdict-fail-solid',
  running: 'bg-verdict-running-solid',
  none: 'bg-hatch',
  pending: 'bg-background-tertiary-default',
};

/** The key of a verdict next to its count or its word: a short piece of the bar in the verdict's fill. */
export function VerdictSwatch({ tone }: { tone: VerdictTone }) {
  return <span aria-hidden className={cx('inline-block h-1.5 w-3 shrink-0 rounded-full', FILL[tone])} />;
}

interface Share {
  tone: VerdictTone;
  count: number;
  /** The word for the verdict, e.g. "pass" or "no verdict". */
  word: string;
}

interface VerdictTrackProps {
  /** In the order to draw them. A share with a count of 0 is left out. */
  shares: Share[];
  /** What the bar says, where no legend beside it does: the bar is then an image with this name. */
  label?: string;
  /**
   * For a bar a few rems wide, as in a table row: 1px gaps and a 2px least share, so its small
   * shares leave a large one its room, and 8px tall.
   */
  narrow?: boolean;
  /** Layout only: its width. */
  className?: string;
}

/**
 * The slim bar on its own: each share as wide as its count, and one with a count never too small
 * to see. With a legend beside it the bar only draws the counts, so it is hidden from screen
 * readers; on its own it takes a `label` that says them.
 */
export function VerdictTrack({ shares, label, narrow, className }: VerdictTrackProps) {
  const track = cx('flex overflow-hidden rounded-full', narrow ? 'h-2 gap-px' : 'h-1.5 gap-0.5', className);
  const segments = shares
    .filter((share) => share.count > 0)
    .map((share) => (
      <span
        key={share.word}
        className={cx('basis-0', narrow ? 'min-w-0.5' : 'min-w-1', FILL[share.tone])}
        style={{ flexGrow: share.count }}
      />
    ));
  if (!label) {
    return (
      <span aria-hidden className={track}>
        {segments}
      </span>
    );
  }
  return (
    <span role="img" aria-label={label} className={track}>
      {segments}
    </span>
  );
}

interface VerdictBarProps {
  /** In the order to draw them. A share with a count of 0 is left out of the bar and the legend. */
  shares: Share[];
  /** Layout only. */
  className?: string;
}

/**
 * How a set of results went, as one slim bar and the count of each verdict next to its key. The
 * counts are the text; the bar only draws them.
 */
export function VerdictBar({ shares, className }: VerdictBarProps) {
  const shown = shares.filter((share) => share.count > 0);
  return (
    <div className={cx('flex flex-wrap items-center gap-x-4 gap-y-2', className)}>
      <VerdictTrack shares={shown} className="min-w-40 flex-1" />
      <ul className="flex flex-wrap items-center gap-x-4 gap-y-1 text-caption-1-regular text-text-secondary">
        {shown.map((share) => (
          <li key={share.word} className="flex items-center gap-1.5 whitespace-nowrap tabular-nums">
            <VerdictSwatch tone={share.tone} />
            {share.count} {share.word}
          </li>
        ))}
      </ul>
    </div>
  );
}
