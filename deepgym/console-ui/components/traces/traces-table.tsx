'use client';

import { RiRouteLine } from '@remixicon/react';
import type { ColumnDef } from '@tanstack/react-table';
import { DataTable, type Paging } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { ScoreBar } from '@/components/ui/score-bar';
import { TraceStatusBadge, VerdictBadge } from '@/components/ui/status-badge';
import { formatDuration, timeAgo } from '@/lib/format';
import type { TraceRow } from '@/lib/types';

const mono = (value: string | null) =>
  value === null ? <span className="text-text-tertiary">-</span> : <span className="font-mono">{value}</span>;

const columns: ColumnDef<TraceRow>[] = [
  {
    id: 'environment',
    accessorKey: 'environment',
    header: 'Environment',
    cell: ({ row }) => (
      <span className="font-mono text-body-2-medium text-text-primary">
        {row.original.environment ?? <span className="text-text-tertiary">unnamed</span>}
      </span>
    ),
  },
  { id: 'agent', accessorKey: 'agent', header: 'Agent', cell: ({ row }) => mono(row.original.agent) },
  {
    id: 'model',
    accessorKey: 'model',
    header: 'Model',
    cell: ({ row }) => mono(row.original.model),
    meta: { className: 'text-text-secondary' },
  },
  {
    id: 'verdict',
    accessorKey: 'verdict',
    header: 'Verdict',
    cell: ({ row }) => <VerdictBadge verdict={row.original} />,
  },
  {
    id: 'status',
    accessorKey: 'status',
    header: 'Status',
    cell: ({ row }) => <TraceStatusBadge status={row.original.status} />,
  },
  {
    id: 'score',
    accessorKey: 'score',
    header: 'Score',
    cell: ({ row }) => <ScoreBar score={row.original.score} />,
  },
  { id: 'steps', accessorKey: 'steps', header: 'Steps', meta: { align: 'end', className: 'font-mono' } },
  {
    id: 'duration',
    accessorKey: 'duration_ms',
    header: 'Duration',
    cell: ({ row }) => formatDuration(row.original.duration_ms),
    meta: { align: 'end', className: 'font-mono text-text-secondary' },
  },
  {
    id: 'started',
    accessorKey: 'started_at',
    header: 'Started',
    cell: ({ row }) => timeAgo(row.original.started_at),
    meta: { align: 'end', className: 'whitespace-nowrap text-text-secondary' },
  },
];

interface TracesTableProps {
  traces: TraceRow[];
  paging: Paging;
  loading: boolean;
  error?: string;
  /** Whether filters are hiding traces, for the empty message. */
  filtered: boolean;
  onOpen: (trace: TraceRow) => void;
}

/** One server page of traces, newest first; Enter or click opens the inspector. */
export function TracesTable({ traces, paging, loading, error, filtered, onOpen }: TracesTableProps) {
  const title = error ? 'Could not load traces' : filtered ? 'No traces match these filters' : 'No traces';
  return (
    <DataTable
      label="Traces"
      data={traces}
      columns={columns}
      onRowAction={onOpen}
      serverPaging={paging}
      empty={
        loading ? (
          <Loading label="Loading traces" />
        ) : (
          <EmptyState icon={RiRouteLine} title={title}>
            {error ?? (filtered ? 'Clear a filter to see more traces.' : null)}
          </EmptyState>
        )
      }
    />
  );
}
