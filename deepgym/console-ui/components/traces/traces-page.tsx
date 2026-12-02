'use client';

import { RiRouteLine } from '@remixicon/react';
import { useRouter } from 'next/navigation';
import { CodeBlock } from '@/components/primitives/code-block';
import { Card } from '@/components/ui/card';
import { EmptyState } from '@/components/ui/empty-state';
import { PageHeader } from '@/components/ui/page-header';
import type { TracePage } from '@/lib/types';
import { usePagedApi } from '@/lib/use-paged-api';
import { useQueryLists } from '@/lib/use-query-param';
import { FILTER_NAMES, TraceFilters } from './trace-filters';
import { TracesTable } from './traces-table';

const RECORD_SNIPPET = `from deepgym import DeepGym, load_environment
from deepgym.traces import AgentMeta

dg = DeepGym(mode='daytona')
with dg.trace(load_environment('todo_list'), AgentMeta(name='my-agent', model='Qwen/Qwen3-8B')) as tr:
    obs = tr.start()
    while not tr.done:
        action, messages = policy(obs)
        obs = tr.step(action, messages).observation
    tr.score()`;

/**
 * Every trace dg.trace recorded, a server page at a time, newest first, with verdict, status,
 * environment, agent and model filters kept in the URL (each repeatable). Polls, so episodes
 * still running appear and finish here.
 */
export function TracesPage() {
  const router = useRouter();
  const [filters, setFilters] = useQueryLists(FILTER_NAMES);
  const query = new URLSearchParams(
    FILTER_NAMES.flatMap((name) => filters[name].map((value) => [name, value])),
  ).toString();
  const { data, error, paging } = usePagedApi<TracePage>('/trace-files', 5000, query);
  const empty = data?.total === 0 && !query && data.unreadable === 0;

  return (
    <>
      <PageHeader
        title="Traces"
        description="Recorded agent episodes: every message, action and screen, with provenance and the verdict."
      />
      {empty ? (
        <Card>
          <EmptyState icon={RiRouteLine} title="No traces recorded yet">
            Record an episode with dg.trace and it shows up here (from ~/.deepgym/traces, or
            $DEEPGYM_TRACES_DIR):
          </EmptyState>
          <CodeBlock code={RECORD_SNIPPET} filename="trace.py" className="mx-auto max-w-2xl" />
        </Card>
      ) : (
        <Card flush>
          <div className="flex flex-wrap items-center gap-2 p-3">
            <TraceFilters value={filters} onChange={setFilters} facets={data?.facets} />
            <span className="ms-auto font-mono text-caption-1-medium text-text-tertiary">
              {data?.total ?? 0} traces
            </span>
          </div>
          {data && data.unreadable > 0 && (
            <p role="status" className="px-4 pb-3 text-caption-1-medium text-status-yellow-text">
              {data.unreadable} trace {data.unreadable === 1 ? 'file' : 'files'} could not be read and{' '}
              {data.unreadable === 1 ? 'is' : 'are'} not listed; the console log names each one.
            </p>
          )}
          <TracesTable
            traces={data?.traces ?? []}
            paging={paging}
            loading={!data && !error}
            error={error}
            filtered={query !== ''}
            onOpen={(trace) => router.push(`/traces/detail/?id=${encodeURIComponent(trace.id)}`)}
          />
        </Card>
      )}
    </>
  );
}
