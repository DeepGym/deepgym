'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { Badge } from '@/components/affect/badge-clean';
import { DataTable, type Paging } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { environmentColumn } from '@/components/ui/name-column';
import { TableLoadError } from '@/components/ui/not-loaded';
import { ScoreBar } from '@/components/ui/score-bar';
import { RunVerdictBadge } from '@/components/ui/status-badge';
import { formatDuration, timeAgo } from '@/lib/format';
import type { RunSummary } from '@/lib/types';

/** A phone keeps the environment and the verdict; the other columns come back with room. */
const columns: ColumnDef<RunSummary>[] = [
  environmentColumn<RunSummary>(),
  {
    id: 'verdict',
    accessorKey: 'passed',
    header: 'Verdict',
    // One badge per row: queued or running until the run finishes, then its verdict.
    cell: ({ row }) => <RunVerdictBadge run={row.original} />,
    // From 40rem, room for "no verdict" and its error type on one line. A narrower table has no
    // floor: the name gets the room a short verdict leaves (`VerdictBadge` caps a long reason).
    meta: { className: '@min-[40rem]:min-w-60' },
  },
  {
    id: 'score',
    accessorKey: 'score',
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
    id: 'reference',
    accessorKey: 'reference',
    header: 'Solution',
    cell: ({ row }) => <Badge>{row.original.reference ? 'reference' : 'custom'}</Badge>,
    meta: { hideBelow: '56rem' },
  },
  {
    id: 'duration',
    accessorKey: 'duration_ms',
    header: 'Duration',
    cell: ({ row }) => formatDuration(row.original.duration_ms),
    meta: {
      align: 'end',
      className: 'whitespace-nowrap tabular-nums text-text-secondary',
      hideBelow: '56rem',
    },
  },
  {
    id: 'created',
    accessorKey: 'created_at',
    header: 'Started',
    cell: ({ row }) => timeAgo(row.original.created_at),
    meta: { align: 'end', className: 'whitespace-nowrap text-text-secondary', hideBelow: '40rem' },
  },
];

interface RunsTableProps {
  /** The page of runs; undefined until one loads. */
  runs: RunSummary[] | undefined;
  paging: Paging;
  /** Why the last request failed. The table says it only while no page has loaded. */
  error?: string;
  onOpen: (run: RunSummary) => void;
}

/** One server page of runs, newest first; Enter or click opens the run. */
export function RunsTable({ runs, paging, error, onOpen }: RunsTableProps) {
  return (
    <DataTable
      label="Runs"
      data={runs ?? []}
      columns={columns}
      onRowAction={onOpen}
      serverPaging={paging}
      empty={
        runs ? (
          <EmptyState title="No runs yet">
            Start one with New run (press N), or run a reference from an environment.
          </EmptyState>
        ) : error ? (
          <TableLoadError what="runs" error={error} />
        ) : (
          <Loading label="Loading runs" />
        )
      }
    />
  );
}
