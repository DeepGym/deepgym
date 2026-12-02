import { cx } from '@/utils/cx';

/** What a share stands for. "none" is no verdict or not checked: a gray hatch, never a color and never 0. */
export type VerdictTone = 'pass' | 'partial' | 'fail' | 'running' | 'none';

const FILL: Record<VerdictTone, string> = {
  pass: 'bg-verdict-pass-solid',
  partial: 'bg-verdict-partial-solid',
  fail: 'bg-verdict-fail-solid',
  running: 'bg-verdict-running-solid',
  none: 'bg-hatch',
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

interface VerdictBarProps {
  /** In the order to draw them. A share with a count of 0 is left out of the bar and the legend. */
  shares: Share[];
  /** Layout only. */
  className?: string;
}

/**
 * How a set of results went, as one slim bar and the count of each verdict next to its key. The
 * counts are the text; the bar only draws them, so it is hidden from screen readers. A share with
 * a count is never too small to see.
 */
export function VerdictBar({ shares, className }: VerdictBarProps) {
  const shown = shares.filter((share) => share.count > 0);
  return (
    <div className={cx('flex flex-wrap items-center gap-x-4 gap-y-2', className)}>
      <span aria-hidden className="flex h-1.5 min-w-40 flex-1 gap-0.5 overflow-hidden rounded-full">
        {shown.map((share) => (
          <span
            key={share.word}
            className={cx('min-w-1 basis-0', FILL[share.tone])}
            style={{ flexGrow: share.count }}
          />
        ))}
      </span>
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
