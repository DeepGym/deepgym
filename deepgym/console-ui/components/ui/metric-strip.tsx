import type { ReactNode } from 'react';
import { CardContent, Card as Surface } from '@/components/affect/card-clean';

/** The small card one fact of a MetricStrip sits on: its label, its value and at most one line under them. */
export function MetricCard({ children }: { children: ReactNode }) {
  return (
    <Surface>
      <CardContent className="flex min-w-0 flex-col gap-1">{children}</CardContent>
    </Surface>
  );
}

/** The label of a fact: one quiet line above its value. */
export const METRIC_LABEL = 'text-body-2-regular text-text-secondary';

/** One labelled fact of a MetricStrip; its value wraps instead of being cut. */
export function Metric({ label, children }: { label: string; children: ReactNode }) {
  return (
    <MetricCard>
      <span className={METRIC_LABEL}>{label}</span>
      <div className="flex min-h-5 min-w-0 flex-wrap items-center gap-x-2 break-words text-body-2-medium text-text-primary">
        {children}
      </div>
    </MetricCard>
  );
}

/**
 * Headline facts as a row of small cards that share the width, in place of big tiles. An overview
 * shows four at most. Up to four wrap in even rows, so no card is left alone beside a gap; past
 * four a card is at least 9rem wide and the row wraps as it fits (`.metric-strip`, app/globals.css).
 */
export function MetricStrip({ children }: { children: ReactNode }) {
  return (
    // The strip's own width decides its columns, not the window's.
    <div className="@container">
      <div className="metric-strip">{children}</div>
    </div>
  );
}
