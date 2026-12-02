'use client';

import { RiFilmLine } from '@remixicon/react';
import type { ColumnDef } from '@tanstack/react-table';
import { CodeBlock } from '@/components/primitives/code-block';
import { Card } from '@/components/ui/card';
import { DataTable } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { FilterSelect } from '@/components/ui/filter-select';
import { Loading } from '@/components/ui/loading';
import { PageHeader } from '@/components/ui/page-header';
import { VerdictBadge } from '@/components/ui/status-badge';
import { useApi } from '@/lib/api';
import { formatScore, timeAgo } from '@/lib/format';
import { EPISODE_VERDICTS, type EpisodeDetail, type EpisodePage, type EpisodeSummary } from '@/lib/types';
import { usePagedApi } from '@/lib/use-paged-api';
import { useQueryParam } from '@/lib/use-query-param';
import { EpisodeReplay } from './episode-replay';

const RECORD_SNIPPET = `from deepgym import DeepGym, load_environment
from deepgym.console import record_episode

dg = DeepGym(mode='daytona')
trajectory, result = dg.run_episode(load_environment('todo_list'), agent)
record_episode(trajectory, result, environment='todo_list')`;

const columns: ColumnDef<EpisodeSummary>[] = [
  {
    id: 'environment',
    accessorKey: 'environment',
    header: 'Environment',
    cell: ({ row }) => (
      <div className="flex min-w-0 flex-col">
        <span
          title={row.original.environment || undefined}
          className="truncate font-mono text-body-2-medium text-text-primary"
        >
          {row.original.environment || 'unnamed'}
        </span>
        <span className="text-caption-2-medium text-text-tertiary">{timeAgo(row.original.created_at)}</span>
      </div>
    ),
  },
  { id: 'steps', accessorKey: 'steps', header: 'Steps', meta: { align: 'end', className: 'font-mono' } },
  {
    id: 'score',
    accessorKey: 'score',
    header: 'Score',
    cell: ({ row }) => formatScore(row.original.score),
    meta: { align: 'end', className: 'font-mono' },
  },
  {
    id: 'verdict',
    header: '',
    cell: ({ row }) => <VerdictBadge verdict={row.original} />,
  },
];

function Replay({ id }: { id: string }) {
  const { data, error } = useApi<EpisodeDetail>(`/episodes/${id}`);
  if (error)
    return (
      <EmptyState icon={RiFilmLine} title="Could not load episode">
        {error}
      </EmptyState>
    );
  if (!data) return <Loading label={`Loading episode ${id}`} />;
  return <EpisodeReplay key={id} episode={data} />;
}

/**
 * Recorded episodes on the left, a server page at a time, filtered by environment and verdict
 * (?environment=, ?verdict=); the selected one (?id=) replays on the right.
 */
export function EpisodesPage() {
  const [environment, setEnvironment] = useQueryParam('environment');
  const [verdict, setVerdict] = useQueryParam('verdict');
  const [selected, setSelected] = useQueryParam('id');
  const filters = new URLSearchParams();
  if (environment) filters.set('environment', environment);
  if (verdict) filters.set('verdict', verdict);
  const { data, error, paging } = usePagedApi<EpisodePage>('/episodes', 10_000, filters.toString());
  const filtered = filters.size > 0;

  return (
    <>
      <PageHeader
        title="Episodes"
        description="Recorded multi-turn and computer-use trajectories, replayed step by step."
      />
      {data?.total === 0 && !filtered ? (
        <Card>
          <EmptyState icon={RiFilmLine} title="No episodes recorded yet">
            Store a finished episode from your agent loop and it shows up here:
          </EmptyState>
          <CodeBlock code={RECORD_SNIPPET} filename="record.py" className="mx-auto max-w-2xl" />
        </Card>
      ) : (
        <div className="grid items-start gap-4 xl:grid-cols-[28rem_minmax(0,1fr)] 2xl:grid-cols-[34rem_minmax(0,1fr)]">
          <Card title="Recorded" flush className="self-start">
            <div className="flex flex-wrap items-center gap-2 px-3 pb-3">
              <FilterSelect
                label="environments"
                value={environment}
                options={data?.environments ?? []}
                onChange={setEnvironment}
              />
              <FilterSelect
                label="verdicts"
                value={verdict}
                options={[...EPISODE_VERDICTS]}
                onChange={setVerdict}
                format={(option) => option.replace('_', ' ')}
              />
              <span className="ms-auto font-mono text-caption-1-medium text-text-tertiary">
                {data?.total ?? 0} episodes
              </span>
            </div>
            <DataTable
              label="Episodes"
              data={data?.episodes ?? []}
              columns={columns}
              onRowAction={(episode) => setSelected(episode.id)}
              serverPaging={paging}
              empty={
                error ? (
                  <EmptyState icon={RiFilmLine} title="Could not load episodes">
                    {error}
                  </EmptyState>
                ) : data ? (
                  <EmptyState icon={RiFilmLine} title="No episodes match">
                    Clear a filter to see more episodes.
                  </EmptyState>
                ) : (
                  <Loading label="Loading episodes" />
                )
              }
            />
          </Card>
          <div className="min-w-0">
            {selected ? (
              <Replay id={selected} />
            ) : (
              <EmptyState icon={RiFilmLine} title="Pick an episode to replay">
                Arrow keys step through it once it is open.
              </EmptyState>
            )}
          </div>
        </div>
      )}
    </>
  );
}
