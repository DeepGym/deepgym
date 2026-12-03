'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { useRouter } from 'next/navigation';
import { Card } from '@/components/ui/card';
import { DataTable } from '@/components/ui/data-table';
import { MetricStrip } from '@/components/ui/metric-strip';
import { environmentColumn } from '@/components/ui/name-column';
import { Notice } from '@/components/ui/notice';
import { Stat } from '@/components/ui/stat';
import { formatTokens } from '@/lib/format';
import { spendText } from '@/lib/job-stats';
import type { JobDetail, JobEnvironmentStats } from '@/lib/types';
import { traceHref } from './results-grid';
import { Amount, categoryColumns, headlineAmount, NUMBER, totalColumns } from './spend';
import { type EpisodeRow, episodeRows, repeatColumn } from './trace-list';

type EnvironmentRow = JobEnvironmentStats & { id: string };

const environmentColumns: ColumnDef<EnvironmentRow>[] = [
  environmentColumn<EnvironmentRow>(),
  {
    id: 'runs',
    accessorKey: 'finished',
    header: 'Runs finished',
    cell: ({ row }) => `${row.original.finished}/${row.original.episode_count}`,
    meta: { ...NUMBER, hideBelow: '40rem' },
  },
  ...categoryColumns<EnvironmentRow>(),
  ...totalColumns<EnvironmentRow>(),
];

const runColumns: ColumnDef<EpisodeRow>[] = [
  environmentColumn<EpisodeRow>(),
  repeatColumn<EpisodeRow>(),
  {
    id: 'steps',
    accessorFn: (row) => row.steps ?? undefined,
    sortUndefined: 'last',
    header: 'Steps',
    cell: ({ row }) => (
      <Amount>{typeof row.original.steps === 'number' ? String(row.original.steps) : '-'}</Amount>
    ),
    meta: { ...NUMBER, hideBelow: '40rem' },
  },
  ...categoryColumns<EpisodeRow>(),
  ...totalColumns<EpisodeRow>(),
];

/**
 * What the job used: the cost and the tokens by category, for the job, each environment and each run.
 * A figure nobody recorded is a dash, never a zero, and totals that miss some runs say they are a
 * lower bound. The job page offers this tab once anything is recorded (`usageRecorded`).
 */
export function JobUsage({ job }: { job: JobDetail }) {
  const router = useRouter();
  const total = spendText(job);
  const { usage } = job;
  return (
    <div className="flex flex-col gap-3">
      {job.usage_complete === false && (
        <Notice tone="warning">
          Some runs recorded no usage, so the tokens and the cost of this job are a lower bound.
        </Notice>
      )}
      {total.recorded && (
        <MetricStrip>
          <Stat label="Cost" {...headlineAmount(total.cost)} />
          <Stat label="All tokens" {...headlineAmount(total.tokens)} />
          <Stat
            label="Input tokens"
            {...headlineAmount(formatTokens(usage?.input_tokens))}
            note={
              usage &&
              `plus ${formatTokens(usage.cache_read_tokens)} cache read, ${formatTokens(usage.cache_write_tokens)} cache write`
            }
          />
          <Stat
            label="Output tokens"
            {...headlineAmount(formatTokens(usage?.output_tokens))}
            note={
              typeof usage?.reasoning_tokens === 'number'
                ? `${formatTokens(usage.reasoning_tokens)} of them reasoning`
                : null
            }
          />
        </MetricStrip>
      )}
      <Card title="By environment" flush>
        <DataTable
          label="Usage by environment"
          data={job.environment_stats.map((stats) => ({ ...stats, id: stats.environment }))}
          columns={environmentColumns}
        />
      </Card>
      <Card title="By run" flush>
        <DataTable
          label="Usage by run"
          data={episodeRows(job)}
          columns={runColumns}
          onRowAction={(row) => row.trace_id && router.push(traceHref(row.trace_id))}
        />
      </Card>
    </div>
  );
}
