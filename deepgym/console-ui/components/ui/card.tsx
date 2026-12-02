import type { ReactNode } from 'react';
import { cx } from '@/utils/cx';

interface CardProps {
  title?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  /** Drop the body padding, e.g. for an edge-to-edge table or rows. */
  flush?: boolean;
}

/** The one card surface: hairline, rounded-2xl, an optional title row and actions, 16px padding. */
export function Card({ title, actions, children, className, flush }: CardProps) {
  const header = Boolean(title || actions);
  return (
    <section
      className={cx(
        'min-w-0 overflow-hidden rounded-2xl border border-separator-border bg-background-primary-default',
        className,
      )}
    >
      {header && (
        <header className="flex min-h-11 items-center justify-between gap-3 px-4 py-2">
          <h2 className="min-w-0 break-words text-body-medium text-text-primary">{title}</h2>
          {actions}
        </header>
      )}
      <div className={flush ? undefined : header ? 'px-4 pb-4' : 'p-4'}>{children}</div>
    </section>
  );
}
