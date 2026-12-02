import type { ReactNode } from 'react';
import { CardContent, CardHeader, Card as Surface } from '@/components/affect/card-clean';
import { cx } from '@/utils/cx';

interface CardProps {
  title?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  /** Layout only: width, grid placement, margin. */
  className?: string;
  /** Drop the body padding, e.g. for an edge-to-edge table or rows. */
  flush?: boolean;
}

/** A section of a page on the one card surface, with an optional title row and actions. */
export function Card({ title, actions, children, className, flush }: CardProps) {
  const header = Boolean(title || actions);
  return (
    <Surface as="section" className={className}>
      {header && <CardHeader title={title} titleAs="h2" action={actions} />}
      {flush ? (
        // The card pads itself by 16px; a flush body grows back to its edges and keeps its corners.
        <div className={cx('overflow-hidden', header ? '-mx-4 -mb-4 rounded-b-lg' : '-m-4 rounded-lg')}>
          {children}
        </div>
      ) : (
        <CardContent>{children}</CardContent>
      )}
    </Surface>
  );
}
