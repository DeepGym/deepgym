'use client';

import { RiPlayCircleLine, RiRestartLine, RiStackLine } from '@remixicon/react';
import { useRouter } from 'next/navigation';
import { useState } from 'react';
import { Button, ButtonLink } from '@/components/base/buttons/button';
import { type TaskRow, TaskRows } from '@/components/primitives/task-rows';
import { Card } from '@/components/ui/card';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { Notice, verdictTone } from '@/components/ui/notice';
import { PageHeader } from '@/components/ui/page-header';
import { RunVerdictBadge } from '@/components/ui/status-badge';
import { api, errorText, useApi } from '@/lib/api';
import { formatScore, timeAgo } from '@/lib/format';
import type { RunDetail, RunPage, RunSummary } from '@/lib/types';
import { useQueryParam } from '@/lib/use-query-param';
import { failuresFirst, isActive, runTaskStatus, verdictLine } from '@/lib/verdict';
import { RunProgress } from './run-progress';
import { RunSource } from './run-source';
import { RunSummary as RunSummaryStrip } from './run-summary';
import { ScoreBreakdown } from './score-breakdown';

function GroupRuns({ run }: { run: RunDetail }) {
  const { data: page } = useApi<RunPage>(`/runs?group_id=${run.group_id}`, 2500, ({ runs }) =>
    runs.some(isActive),
  );
  const data = page?.runs;
  if (!data || data.length < 2) return null;
  const running = data.filter(isActive).length;
  const failed = data.filter((item) => item.passed === false).length;
  const unjudged = data.filter((item) => !isActive(item) && item.passed === null).length;
  const rows: TaskRow[] = data.map((item) => ({
    key: item.id,
    label: item.environment,
    meta: formatScore(item.score),
    status: runTaskStatus(item),
    badge: <RunVerdictBadge run={item} />,
    href: `/runs/detail/?id=${item.id}`,
    current: item.id === run.id,
  }));
  // Runs without a verdict are neither passes nor failures, so they hold the eval's verdict back.
  const passed = running || (failed === 0 && unjudged > 0) ? null : failed === 0;
  return (
    <Card title={`Eval ${run.group_id}, ${data.length} runs`} flush>
      <div className="px-4 pb-3">
        <Notice tone={verdictTone(passed)}>
          {running
            ? `Eval running: ${data.length - running} of ${data.length} runs done`
            : passed === null
              ? `No eval verdict: ${unjudged} of ${data.length} runs have no verdict`
              : verdictLine('Eval', passed, failed, data.length, 'run')}
        </Notice>
      </div>
      <div className="border-t border-separator-border">
        <TaskRows rows={failuresFirst(rows)} />
      </div>
    </Card>
  );
}

/** One run: headline facts, per-case results, solution and verifier output. Polls until it finishes. */
export function RunDetailPage() {
  const router = useRouter();
  const [id] = useQueryParam('id');
  const { data: run, error } = useApi<RunDetail>(id ? `/runs/${id}` : null, 1500, isActive);
  const [rerunning, setRerunning] = useState(false);
  // Kept with the run it was for, since the page stays mounted when ?id= changes.
  const [rerunError, setRerunError] = useState<{ id: string; message: string }>();

  if (!id || error) {
    return (
      <EmptyState icon={RiPlayCircleLine} title={id ? 'Run not found' : 'No run selected'}>
        {error && <p className="mb-3">{error}</p>}
        <ButtonLink size="small" variant="secondary" href="/runs/">
          Back to runs
        </ButtonLink>
      </EmptyState>
    );
  }
  if (!run) return <Loading label={`Loading run ${id}`} />;

  const rerun = async () => {
    setRerunning(true);
    setRerunError(undefined);
    try {
      const body = {
        environments: [run.environment],
        mode: run.mode,
        solution: run.reference ? null : run.solution,
      };
      const [created] = await api<RunSummary[]>('/runs', { method: 'POST', body: JSON.stringify(body) });
      router.push(`/runs/detail/?id=${created.id}`);
    } catch (caught) {
      setRerunError({ id: run.id, message: errorText(caught) });
    } finally {
      setRerunning(false);
    }
  };

  return (
    <>
      <PageHeader
        breadcrumb={[
          { label: 'Runs', href: '/runs/' },
          { label: <span className="font-mono">{run.id}</span> },
        ]}
        title={run.environment}
        description={`${run.reference ? 'Reference' : 'Custom'} solution, started ${timeAgo(run.created_at)}`}
        actions={
          <>
            <Button
              variant="secondary"
              leadingIcon={RiStackLine}
              onClick={() => router.push(`/environments/?env=${encodeURIComponent(run.environment)}`)}
            >
              Environment
            </Button>
            <Button leadingIcon={RiRestartLine} disabled={rerunning || isActive(run)} onClick={rerun}>
              Run again
            </Button>
          </>
        }
      />
      {rerunError?.id === run.id && (
        <Notice tone="error" className="mb-4">
          Could not run again: {rerunError.message}
        </Notice>
      )}
      <RunSummaryStrip run={run} />
      {isActive(run) && <RunProgress run={run} />}
      {run.error && (
        <Card title="Error" className="mt-4">
          <pre className="scrollbar-thin max-h-80 overflow-auto rounded-xl bg-background-secondary-default px-3 py-2 font-mono text-body-2-regular break-words whitespace-pre-wrap text-text-error-primary">
            {run.error}
          </pre>
        </Card>
      )}
      <div className="mt-4 grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_22rem]">
        <div className="flex min-w-0 flex-col gap-4">
          {run.result && <ScoreBreakdown result={run.result} />}
          <RunSource run={run} />
        </div>
        <div className="flex min-w-0 flex-col gap-4">
          <GroupRuns run={run} />
          <Card title="Identifiers">
            <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1.5 text-caption-1-medium">
              <dt className="text-text-tertiary">Run</dt>
              <dd className="font-mono break-all text-text-primary">{run.id}</dd>
              <dt className="text-text-tertiary">Eval</dt>
              <dd className="font-mono break-all text-text-primary">{run.group_id}</dd>
              <dt className="text-text-tertiary">Sandbox</dt>
              <dd className="font-mono break-all text-text-primary">{run.result?.sandbox_id ?? '-'}</dd>
            </dl>
          </Card>
        </div>
      </div>
    </>
  );
}
