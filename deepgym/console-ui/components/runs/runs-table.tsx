'use client';

import { RiPlayCircleLine } from '@remixicon/react';
import type { ColumnDef } from '@tanstack/react-table';
import { Chip } from '@/components/base/badges/chip';
import { DataTable, type Paging } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { ScoreBar } from '@/components/ui/score-bar';
import { StatusBadge, VerdictBadge } from '@/components/ui/status-badge';
import { formatDuration, timeAgo } from '@/lib/format';
import type { RunSummary } from '@/lib/types';
import { runVerdict } from '@/lib/verdict';

const columns: ColumnDef<RunSummary>[] = [
  {
    id: 'environment',
    accessorKey: 'environment',
    header: 'Environment',
    cell: ({ row }) => (
      <span className="font-mono text-body-2-medium text-text-primary">{row.original.environment}</span>
    ),
  },
  {
    id: 'status',
    accessorKey: 'status',
    header: 'Status',
    cell: ({ row }) => <StatusBadge status={row.original.status} />,
  },
  {
    id: 'score',
    accessorKey: 'score',
    header: 'Score',
    cell: ({ row }) => <ScoreBar score={row.original.score} />,
  },
  {
    id: 'verdict',
    accessorKey: 'passed',
    header: 'Verdict',
    cell: ({ row }) => <VerdictBadge verdict={runVerdict(row.original)} />,
  },
  {
    id: 'provider',
    accessorKey: 'provider',
    header: 'Provider',
    meta: { className: 'font-mono text-text-secondary' },
  },
  {
    id: 'reference',
    accessorKey: 'reference',
    header: 'Solution',
    cell: ({ row }) => (
      <Chip variant="caption" color="neutral">
        {row.original.reference ? 'reference' : 'custom'}
      </Chip>
    ),
  },
  {
    id: 'duration',
    accessorKey: 'duration_ms',
    header: 'Duration',
    cell: ({ row }) => formatDuration(row.original.duration_ms),
    meta: { align: 'end', className: 'font-mono text-text-secondary' },
  },
  {
    id: 'created',
    accessorKey: 'created_at',
    header: 'Started',
    cell: ({ row }) => timeAgo(row.original.created_at),
    meta: { align: 'end', className: 'whitespace-nowrap text-text-secondary' },
  },
];

interface RunsTableProps {
  runs: RunSummary[];
  paging: Paging;
  loading: boolean;
  error?: string;
  onOpen: (run: RunSummary) => void;
}

/** One server page of runs, newest first; Enter or click opens the run. */
export function RunsTable({ runs, paging, loading, error, onOpen }: RunsTableProps) {
  return (
    <DataTable
      label="Runs"
      data={runs}
      columns={columns}
      onRowAction={onOpen}
      serverPaging={paging}
      empty={
        loading ? (
          <Loading label="Loading runs" />
        ) : (
          <EmptyState icon={RiPlayCircleLine} title={error ? 'Could not load runs' : 'No runs yet'}>
            {error ?? 'Start one with New run (press N), or run a reference from an environment.'}
          </EmptyState>
        )
      }
    />
  );
}
