import type { ReactNode } from 'react';

interface EmptyStateProps {
  /** What is missing, e.g. "No runs yet". */
  title: string;
  /** The next action, or one short hint, on the same line. */
  children?: ReactNode;
}

/** An empty section in one line: what is missing, then the next action. It never fills a panel. */
export function EmptyState({ title, children }: EmptyStateProps) {
  return (
    <div className="flex flex-wrap items-center gap-x-2 gap-y-1 wrap-anywhere py-2 text-body-2-regular text-text-secondary">
      <span className="text-text-primary">{title}</span>
      {children}
    </div>
  );
}
