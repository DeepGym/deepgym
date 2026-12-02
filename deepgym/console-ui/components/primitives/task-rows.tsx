'use client';
// Adapted from Beautiful UI "Task Rows" (https://beautifului.dev), MIT. See ./LICENSE.
// Changes: driven by real statuses instead of a demo timeline, links per row, inline detail sublines,
// BoardUI tokens, the console's status chips instead of a status icon and pill, and hairline rows
// that sit inside a card rather than a box of their own.

import Link from 'next/link';
import type { ReactNode } from 'react';
import type { TaskStatus } from '@/lib/verdict';
import { cx } from '@/utils/cx';

export interface TaskRow {
  key: string;
  label: ReactNode;
  /** One line under the label, e.g. a metric or a check's details; shown in full when the row failed or was inconclusive. */
  subline?: string;
  /** Right-aligned mono value, e.g. a score. */
  meta?: string;
  /** How much the row needs attention; failed and inconclusive rows show their subline in full. */
  status: TaskStatus;
  /** The row's verdict or lifecycle chip (VerdictBadge, StatusBadge, QAStatusBadge). */
  badge: ReactNode;
  href?: string;
  /** The row the page is about, shown selected. */
  current?: boolean;
}

function RowBody({ row }: { row: TaskRow }) {
  const full = row.status === 'failed' || row.status === 'inconclusive';
  return (
    <>
      <span className="flex min-w-0 flex-1 flex-col gap-0.5">
        <span className="break-words text-body-2-medium text-text-primary">{row.label}</span>
        {row.subline && (
          <span
            title={full ? undefined : row.subline}
            className={cx(
              'text-caption-1-medium',
              full ? 'break-words whitespace-pre-wrap' : 'truncate text-text-tertiary',
              row.status === 'failed' && 'text-text-error-primary',
              row.status === 'inconclusive' && 'text-text-secondary',
            )}
          >
            {row.subline}
          </span>
        )}
      </span>
      {row.meta && (
        <span className="shrink-0 font-mono text-caption-1-medium leading-5 text-text-secondary tabular-nums">
          {row.meta}
        </span>
      )}
      <span className="flex shrink-0 justify-end">{row.badge}</span>
    </>
  );
}

const ROW =
  'flex min-h-10 w-full items-start gap-3 px-4 py-2.5 text-start outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-border-focus-ring';

/** Compact status list for inside a card or drawer: one hairline row per task, its chip on the right. */
export function TaskRows({ rows }: { rows: TaskRow[] }) {
  return (
    <ul className="flex flex-col divide-y divide-separator-border">
      {rows.map((row, index) => (
        <li
          key={row.key}
          className={cx(
            'transition-colors hover:bg-background-secondary-hover',
            row.current && 'bg-background-secondary-hover',
          )}
          style={{
            animation: `fade-up 400ms cubic-bezier(0.23,1,0.32,1) ${Math.min(index, 10) * 40}ms both`,
          }}
        >
          {row.href ? (
            <Link href={row.href} aria-current={row.current ? 'page' : undefined} className={ROW}>
              <RowBody row={row} />
            </Link>
          ) : (
            <div className={ROW}>
              <RowBody row={row} />
            </div>
          )}
        </li>
      ))}
    </ul>
  );
}
