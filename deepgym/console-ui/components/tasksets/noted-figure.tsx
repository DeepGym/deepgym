import type { ReactNode } from 'react';

interface NotedFigureProps {
  /** What the figure covers, such as "3 of 5"; nothing follows the figure without one. */
  note?: ReactNode;
  children: ReactNode;
}

/** A table's figure with a small note after it on the same line. */
export function NotedFigure({ note, children }: NotedFigureProps) {
  return (
    <span className="inline-flex items-baseline gap-1.5">
      {children}
      {note && <span className="text-caption-2-medium text-text-tertiary">{note}</span>}
    </span>
  );
}
