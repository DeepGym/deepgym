'use client';

import { RiStackLine } from '@remixicon/react';
import type { ColumnDef } from '@tanstack/react-table';
import { useRouter } from 'next/navigation';
import { Card } from '@/components/ui/card';
import { DataTable } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { formatDuration, formatPercent } from '@/lib/format';
import { passRate, worstFirst } from '@/lib/stats';
import type { EnvironmentStats } from '@/lib/types';

type HealthRow = EnvironmentStats & { id: string };

/** A count in red once it is above zero; the column header names it. */
const alertCount = (value: number) => (
  <span className={value > 0 ? 'text-text-error-primary' : undefined}>{value}</span>
);

const columns: ColumnDef<HealthRow>[] = [
  {
    id: 'environment',
    accessorKey: 'environment',
    header: 'Environment',
    meta: { className: 'font-mono text-text-primary' },
  },
  { id: 'runs', accessorKey: 'runs', header: 'Runs', meta: { align: 'end', className: 'font-mono' } },
  {
    id: 'pass',
    accessorFn: (env) => passRate(env) ?? -1,
    header: 'Pass rate',
    cell: ({ row }) => formatPercent(passRate(row.original)),
    meta: { align: 'end', className: 'font-mono' },
  },
  {
    id: 'no_verdict',
    accessorKey: 'no_verdict_count',
    header: 'No verdict',
    cell: ({ row }) => alertCount(row.original.no_verdict_count),
    meta: { align: 'end', className: 'font-mono' },
  },
  {
    id: 'time',
    accessorKey: 'mean_duration_ms',
    header: 'Avg time',
    cell: ({ row }) => formatDuration(row.original.mean_duration_ms),
    meta: { align: 'end', className: 'font-mono text-text-secondary' },
  },
  {
    id: 'errors',
    accessorKey: 'errors',
    header: 'Errors',
    cell: ({ row }) => alertCount(row.original.errors),
    meta: { align: 'end', className: 'font-mono' },
  },
];

interface EnvHealthProps {
  /** Per-environment totals of the window; undefined while loading. */
  environments: EnvironmentStats[] | undefined;
  error?: string;
}

/** A row per environment run in the window, lowest pass rate first; a row opens its runs. */
export function EnvHealth({ environments, error }: EnvHealthProps) {
  const router = useRouter();
  return (
    <Card title="Environment health" flush>
      {environments?.length ? (
        <DataTable
          label="Environment health"
          data={worstFirst(environments).map((env) => ({ ...env, id: env.environment }))}
          columns={columns}
          onRowAction={(env) => router.push(`/runs/?environment=${encodeURIComponent(env.environment)}`)}
        />
      ) : error || environments ? (
        <EmptyState icon={RiStackLine} title={error ? 'Could not load stats' : 'No runs in this window'}>
          {error ?? 'Start one with New run, or pick a longer range.'}
        </EmptyState>
      ) : (
        <Loading label="Loading stats" />
      )}
    </Card>
  );
}
