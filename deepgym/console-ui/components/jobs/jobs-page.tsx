'use client';

import { useRouter } from 'next/navigation';
import { Button } from '@/components/affect/button-clean';
import { COUNTED_TRACES, RecentTraces } from '@/components/overview/recent-traces';
import { Card } from '@/components/ui/card';
import { LoadError } from '@/components/ui/not-loaded';
import { PageHeader } from '@/components/ui/page-header';
import { useApi } from '@/lib/api';
import type { JobPage, TracePage } from '@/lib/types';
import { useHotkey } from '@/lib/use-hotkey';
import { usePagedApi } from '@/lib/use-paged-api';
import { useQueryParam } from '@/lib/use-query-param';
import { JobsStats } from './jobs-stats';
import { JobsTable } from './jobs-table';
import { NewJobDialog } from './new-job-dialog';

/**
 * The headline over every job, the jobs table a server page at a time, the newest traces (a job's
 * runs are traces), and the New job dialog (?new=).
 */
export function JobsPage() {
  const router = useRouter();
  const [newJob, setNewJob] = useQueryParam('new');
  useHotkey('n', () => setNewJob('1'), newJob === null);
  const { data, error, paging } = usePagedApi<JobPage>('/jobs', 2500);
  // The headline adds up every job on each poll, the table's page being one of many. Past a few
  // thousand jobs that wants a totals route on the server.
  const all = useApi<JobPage>('/jobs', 5000);
  // Asked for once there is a job to have made a trace: before the first job the page is one line.
  const traces = useApi<TracePage>(data?.total ? `/trace-files?limit=${COUNTED_TRACES}` : null, 5000);

  return (
    <>
      <PageHeader
        title="Jobs"
        description="Run a model or agent over environments, k times each, and compare verdicts. Updates live."
        actions={
          <Button size="sm" onClick={() => setNewJob('1')}>
            New job
          </Button>
        }
      />
      <div className="flex flex-col gap-3">
        {data && <LoadError what="the jobs" error={error} stale />}
        {/* Totals that did not load have no dashes to wait behind: the table says why under them. */}
        {(all.data || !all.error) && <JobsStats jobs={all.data?.jobs} />}
        <Card flush>
          <JobsTable
            jobs={data?.jobs}
            paging={paging}
            error={error}
            onOpen={(job) => router.push(`/jobs/detail/?id=${job.id}`)}
          />
        </Card>
        {data?.total ? <RecentTraces page={traces.data} error={traces.error} /> : null}
      </div>
      <NewJobDialog
        open={newJob !== null}
        onClose={() => setNewJob(null)}
        onCreated={(job) => router.push(`/jobs/detail/?id=${job.id}`)}
      />
    </>
  );
}
