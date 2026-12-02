'use client';

import { RiRobot2Line } from '@remixicon/react';
import type { ColumnDef } from '@tanstack/react-table';
import { DataTable, type Paging } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { ScoreBar } from '@/components/ui/score-bar';
import { StatusBadge } from '@/components/ui/status-badge';
import { formatPercent, timeAgo } from '@/lib/format';
import { jobTitle } from '@/lib/job-stats';
import type { JobSummary } from '@/lib/types';
import { cx } from '@/utils/cx';
import { JobProgress } from './job-progress';

const mono = 'font-mono text-text-secondary';

const columns: ColumnDef<JobSummary>[] = [
  {
    id: 'job',
    header: 'Job',
    cell: ({ row }) => (
      <span className="font-mono text-body-2-medium text-text-primary">{jobTitle(row.original)}</span>
    ),
  },
  { id: 'agent', accessorKey: 'agent', header: 'Agent', meta: { className: mono } },
  { id: 'model', accessorKey: 'model', header: 'Model', meta: { className: mono } },
  { id: 'repeats', accessorKey: 'repeats', header: 'k', meta: { align: 'end', className: mono } },
  {
    id: 'status',
    accessorKey: 'status',
    header: 'Status',
    cell: ({ row }) => <StatusBadge status={row.original.status} />,
  },
  {
    id: 'progress',
    header: 'Progress',
    cell: ({ row }) => <JobProgress totals={row.original} className="w-32" />,
  },
  {
    id: 'mean',
    accessorKey: 'mean_score',
    header: 'Mean score',
    cell: ({ row }) => <ScoreBar score={row.original.mean_score} />,
  },
  {
    id: 'pass',
    accessorKey: 'pass_at_1',
    header: 'pass@1',
    cell: ({ row }) => formatPercent(row.original.pass_at_1),
    meta: { align: 'end', className: 'font-mono text-text-primary' },
  },
  {
    id: 'no_verdict',
    accessorKey: 'no_verdict',
    header: 'No verdict',
    cell: ({ row }) => (
      <span className={cx(row.original.no_verdict > 0 && 'text-status-yellow-text')}>
        {row.original.no_verdict}
      </span>
    ),
    meta: { align: 'end', className: mono },
  },
  {
    id: 'created',
    accessorKey: 'created_at',
    header: 'Started',
    cell: ({ row }) => timeAgo(row.original.created_at),
    meta: { align: 'end', className: 'whitespace-nowrap text-text-secondary' },
  },
];

interface JobsTableProps {
  jobs: JobSummary[];
  paging: Paging;
  loading: boolean;
  error?: string;
  onOpen: (job: JobSummary) => void;
}

/**
 * One server page of jobs, newest first; Enter or click opens the job. Mean score and pass@1
 * count judged episodes only; episodes without a verdict are counted apart.
 */
export function JobsTable({ jobs, paging, loading, error, onOpen }: JobsTableProps) {
  return (
    <DataTable
      label="Jobs"
      data={jobs}
      columns={columns}
      onRowAction={onOpen}
      serverPaging={paging}
      empty={
        <EmptyState
          icon={RiRobot2Line}
          title={error ? 'Could not load jobs' : loading ? 'Loading jobs' : 'No jobs yet'}
        >
          {error ?? (loading ? null : 'Run a model or agent over environments with New job (press N).')}
        </EmptyState>
      }
    />
  );
}
