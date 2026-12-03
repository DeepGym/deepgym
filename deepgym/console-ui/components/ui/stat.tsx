import type { ReactNode } from 'react';
import type { Delta } from '@/lib/stats';
import { cx } from '@/utils/cx';
import { METRIC_LABEL, MetricCard } from './metric-strip';

/** The color of a change by whether it is an improvement: here and wherever a change stands alone. */
export const DELTA_TONE: Record<Delta['tone'], string> = {
  good: 'text-verdict-pass',
  bad: 'text-verdict-fail',
  neutral: 'text-text-secondary',
};

/**
 * What a strip's stats say before their data is there: a dash for each value and no note under it,
 * since nothing is known yet. With the data, each text as it is.
 */
export function untilLoaded(loaded: boolean) {
  return {
    value: (text: string): string => (loaded ? text : '-'),
    note: (text: string): string | undefined => (loaded ? text : undefined),
  };
}

interface StatProps {
  label: string;
  value: string;
  /** A status mark before the value, e.g. the swatch of the verdict the number counts. */
  mark?: ReactNode;
  /** Change vs the previous window, coloured by whether it is an improvement. */
  delta?: Delta | null;
  /** A few words after the value, following the delta when there is one (e.g. "vs prev 7d"). */
  hint?: string;
  /** Breakdown on its own line, shown whether or not there is a delta (e.g. "judged 70%"). */
  note?: string | null;
}

/**
 * A headline number as one card of a MetricStrip: the label, the value, then one line of
 * breakdown. A change sits at the end of the value's line; without one the hint follows the value
 * like a unit. Every line wraps in a narrow card.
 */
export function Stat({ label, value, mark, delta, hint, note }: StatProps) {
  return (
    <MetricCard>
      <span className={METRIC_LABEL}>{label}</span>
      <span className="flex flex-wrap items-baseline gap-x-2">
        <span className="flex items-center gap-2 text-stat-value text-text-primary">
          {mark}
          {value}
        </span>
        {(delta || hint) && (
          <span className={cx('text-caption-1-regular text-text-tertiary', delta && 'ms-auto')}>
            {delta && <span className={cx('tabular-nums', DELTA_TONE[delta.tone])}>{delta.change}</span>}
            {delta && hint && ' '}
            {hint}
          </span>
        )}
      </span>
      {note && <span className="text-caption-1-regular text-text-tertiary">{note}</span>}
    </MetricCard>
  );
}
