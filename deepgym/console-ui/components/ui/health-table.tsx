'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { useMemo } from 'react';
import { Card } from '@/components/ui/card';
import { ColumnHead } from '@/components/ui/column-head';
import { DataTable, NAME_CELL } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { NameLine } from '@/components/ui/name-column';
import { formatDuration, formatPercent, formatScore } from '@/lib/format';
import { judgedPassRate } from '@/lib/stats';
import type { RunTotals } from '@/lib/types';

/** The totals of the runs of one thing (an environment, a provider), with its name as the id. */
export type HealthRow = RunTotals & { id: string };

const PAGE_SIZE = 10;

/** A count that stays quiet at zero. It is a number to read, never a mark: no color at any value. */
const count = (value: number) => <span className={value ? undefined : 'text-text-tertiary'}>{value}</span>;

/**
 * A number column: one width for all of them, so the numbers sit together and the name has the
 * rest. On a phone the width is the header's, to leave the name more room.
 */
const NUMBER = 'min-w-24 whitespace-nowrap tabular-nums @min-[40rem]:min-w-28';

/** A phone keeps the name, the pass rate and the no verdict count; the rest come back with room. */
const TOTALS: ColumnDef<HealthRow>[] = [
  {
    // The totals come from `/runs/stats`, which counts solution runs only, not models' traces.
    id: 'runs',
    accessorKey: 'runs',
    header: 'Solution runs',
    meta: { align: 'end', className: NUMBER, hideBelow: '40rem' },
  },
  {
    id: 'pass',
    // Of the judged runs only. With none judged there is no rate, and the row sorts last.
    accessorFn: (row) => judgedPassRate(row) ?? undefined,
    sortUndefined: 'last',
    header: 'Pass rate',
    cell: ({ row }) => formatPercent(judgedPassRate(row.original)),
    meta: { align: 'end', className: NUMBER },
  },
  {
    id: 'score',
    // Of the judged runs only, like the pass rate.
    accessorFn: (row) => row.judged_mean_score ?? undefined,
    sortUndefined: 'last',
    header: 'Mean score',
    cell: ({ row }) => formatScore(row.original.judged_mean_score),
    meta: { align: 'end', className: NUMBER, hideBelow: '40rem' },
  },
  {
    id: 'no_verdict',
    accessorKey: 'no_verdict_count',
    header: 'No verdict',
    cell: ({ row }) => count(row.original.no_verdict_count),
    meta: { align: 'end', className: NUMBER },
  },
  {
    id: 'time',
    accessorKey: 'mean_duration_ms',
    header: 'Avg time',
    cell: ({ row }) => formatDuration(row.original.mean_duration_ms),
    meta: { align: 'end', className: `${NUMBER} text-text-secondary`, hideBelow: '56rem' },
  },
  {
    id: 'errors',
    accessorKey: 'errors',
    header: () => (
      <ColumnHead
        label="Errors"
        tip="Runs that ended with an error type: a fail such as a patch that did not apply, or a run with no verdict."
      />
    ),
    cell: ({ row }) => count(row.original.errors),
    meta: { align: 'end', className: NUMBER, hideBelow: '56rem' },
  },
];

interface HealthTableProps {
  /** The card's title, which also names the table. */
  title: string;
  /** What a row stands for: the heading of the name column. */
  subject: string;
  /** A row per name, in the order to list them; undefined while loading. */
  rows: HealthRow[] | undefined;
  error?: string;
  /** The one line shown when there is no row. */
  empty: { title: string; hint: string };
  /** Open the runs behind a row. */
  onOpen: (id: string) => void;
}

/**
 * How the runs of each environment, or of each provider, went: a row per name with its run count,
 * judged pass rate and mean score, no verdict count, mean time and errors. A row opens its runs.
 * Runs without a verdict are counted in their own column and never lower the rate.
 */
export function HealthTable({ title, subject, rows, error, empty, onOpen }: HealthTableProps) {
  // One list of columns for as long as the subject stays, so the table keeps its sorting.
  const columns = useMemo<ColumnDef<HealthRow>[]>(
    () => [
      {
        id: 'name',
        accessorKey: 'id',
        header: subject,
        cell: ({ row }) => <NameLine text={row.original.id} className="block" />,
        meta: { className: `${NAME_CELL} font-mono text-text-primary` },
      },
      ...TOTALS,
    ],
    [subject],
  );
  return (
    <Card title={title} flush={Boolean(rows?.length)}>
      {rows?.length ? (
        <DataTable
          label={title}
          data={rows}
          columns={columns}
          pageSize={PAGE_SIZE}
          onRowAction={(row) => onOpen(row.id)}
        />
      ) : error || rows ? (
        <EmptyState title={error ? 'Could not load stats' : empty.title}>{error ?? empty.hint}</EmptyState>
      ) : (
        <Loading label="Loading stats" />
      )}
    </Card>
  );
}
