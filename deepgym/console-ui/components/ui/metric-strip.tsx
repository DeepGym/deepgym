import type { ReactNode } from 'react';
import { Card } from './card';

/** One labelled fact of a MetricStrip; its value wraps instead of being cut. */
export function Metric({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex min-w-0 flex-col gap-1.5 border-s border-t border-separator-border px-4 py-3">
      <span className="text-section-label text-text-tertiary">{label}</span>
      <div className="flex min-h-6 min-w-0 flex-wrap items-center gap-x-2 break-words text-body-medium text-text-primary">
        {children}
      </div>
    </div>
  );
}

/**
 * A card of headline facts with hairlines between them. Facts are at least 9rem wide and wrap to
 * another row when the page is narrow; the card clips the outer hairlines.
 */
export function MetricStrip({ children }: { children: ReactNode }) {
  return (
    <Card flush>
      <div className="-ms-px -mt-px grid grid-cols-[repeat(auto-fit,minmax(9rem,1fr))]">{children}</div>
    </Card>
  );
}
