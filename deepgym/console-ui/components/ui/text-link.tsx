import Link from 'next/link';
import type { ComponentProps } from 'react';
import { cx } from '@/utils/cx';

/** A link inside a sentence or a table cell: the accent, underlined on hover, with the focus ring. */
export function TextLink({ className, ...props }: ComponentProps<typeof Link>) {
  return (
    <Link
      {...props}
      className={cx(
        'rounded-sm text-accent outline-none hover:underline focus-visible:ring-2 focus-visible:ring-border-focus-ring',
        className,
      )}
    />
  );
}
