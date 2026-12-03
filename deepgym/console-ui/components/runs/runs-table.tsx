'use client';

import type { ColumnDef } from '@tanstack/react-table';
import type { ReactNode } from 'react';
import { solverLabel } from '@/components/environments/evidence';
import { TraceNameCell } from '@/components/traces/trace-name';
import { Dash } from '@/components/ui/dash';
import { DataTable, NAME_CELL, type Paging } from '@/components/ui/data-table';
import { Loading } from '@/components/ui/loading';
import { NameLine } from '@/components/ui/name-column';
import { TableLoadError } from '@/components/ui/not-loaded';
import { ScoreBar } from '@/components/ui/score-bar';
import { StatusBadge, VerdictBadge } from '@/components/ui/status-badge';
import { formatDuration, timeAgo } from '@/lib/format';
import type { AttemptRow } from '@/lib/types';
import { isActive } from '@/lib/verdict';

/** A phone keeps the environment and the verdict; the other columns come back with room. */
const columns: ColumnDef<AttemptRow>[] = [
  {
    id: 'environment',
    header: 'Environment',
    // A model's run is named as its trace is everywhere: by the server's title, never by an id it
    // falls back to. A solution run's title is its gym's name.
    cell: ({ row }) => {
      const { trace_id: traceId, title } = row.original;
      return traceId === null ? (
        <NameLine text={title} className="block" />
      ) : (
        <TraceNameCell trace={{ id: traceId, title }} />
      );
    },
    meta: { className: `${NAME_CELL} text-text-primary` },
  },
  {
    id: 'solver',
    header: 'Model',
    // A model's name, or which solution ran: the reference or a pasted one.
    cell: ({ row }) => <NameLine text={solverLabel(row.original.solver)} className="block" />,
    meta: { className: 'text-text-secondary', hideBelow: '56rem' },
  },
  {
    id: 'verdict',
    header: 'Verdict',
    // One badge per row: queued or running until the run finishes, then its verdict.
    cell: ({ row }) =>
      isActive(row.original) ? (
        <StatusBadge status={row.original.status} />
      ) : (
        <VerdictBadge verdict={row.original} />
      ),
    // From 40rem, room for "no verdict" and its error type on one line. A narrower table has no
    // floor: the name gets the room a short verdict leaves (`VerdictBadge` caps a long reason).
    meta: { className: '@min-[40rem]:min-w-60' },
  },
  {
    id: 'score',
    header: 'Score',
    // The bar takes the color of the badge beside it: red for a run that failed, whatever it scored.
    cell: ({ row }) => <ScoreBar score={row.original.score} tone={row.original.passed ? 'good' : 'bad'} />,
    meta: { hideBelow: '40rem' },
  },
  {
    id: 'provider',
    accessorKey: 'provider',
    header: 'Provider',
    meta: { className: 'font-mono whitespace-nowrap text-text-secondary', hideBelow: '56rem' },
  },
  {
    id: 'steps',
    header: 'Steps',
    // A solution runs in one go: it takes no steps.
    cell: ({ row }) => row.original.steps ?? <Dash />,
    meta: { align: 'end', className: 'tabular-nums text-text-secondary', hideBelow: '56rem' },
  },
  {
    id: 'duration',
    header: 'Duration',
    cell: ({ row }) => formatDuration(row.original.duration_ms),
    meta: {
      align: 'end',
      className: 'whitespace-nowrap tabular-nums text-text-secondary',
      hideBelow: '56rem',
    },
  },
  {
    id: 'started',
    header: 'Started',
    cell: ({ row }) => timeAgo(row.original.started_at),
    meta: { align: 'end', className: 'whitespace-nowrap text-text-secondary', hideBelow: '40rem' },
  },
];

interface RunsTableProps {
  /** The page of runs; undefined until one loads. */
  runs: AttemptRow[] | undefined;
  paging: Paging;
  /** What the list says when it loaded empty. */
  none: ReactNode;
  /** Why the last request failed. The table says it only while no page has loaded. */
  error?: string;
  onOpen: (run: AttemptRow) => void;
}

/** One server page of runs, models' and solutions', newest first; Enter or click opens the run. */
export function RunsTable({ runs, paging, none, error, onOpen }: RunsTableProps) {
  return (
    <DataTable
      label="Runs"
      data={runs ?? []}
      columns={columns}
      onRowAction={onOpen}
      serverPaging={paging}
      empty={
        runs ? none : error ? <TableLoadError what="runs" error={error} /> : <Loading label="Loading runs" />
      }
    />
  );
}
