'use client';

import { RiRobot2Line, RiStopCircleLine } from '@remixicon/react';
import { useState } from 'react';
import { Button, ButtonLink } from '@/components/base/buttons/button';
import { Tab, TabPanel, Tabs } from '@/components/base/tabs/tabs';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { Notice } from '@/components/ui/notice';
import { PageHeader } from '@/components/ui/page-header';
import { StatusBadge } from '@/components/ui/status-badge';
import { TabStrip } from '@/components/ui/tab-strip';
import { api, errorText, useApi } from '@/lib/api';
import { timeAgo } from '@/lib/format';
import { isWorking, jobTitle } from '@/lib/job-stats';
import type { JobDetail } from '@/lib/types';
import { useQueryParam } from '@/lib/use-query-param';
import { JobExport } from './job-export';
import { JobOverview } from './job-overview';
import { JobTraces } from './job-traces';

/** Cancel a job's queued runs, showing why if the console refuses. */
function CancelButton({ job, onCancelled }: { job: JobDetail; onCancelled: () => Promise<void> }) {
  const [busy, setBusy] = useState(false);
  // Kept with the job it was for, since the page stays mounted when ?id= changes.
  const [failure, setFailure] = useState<{ id: string; message: string }>();
  const cancel = async () => {
    setBusy(true);
    setFailure(undefined);
    try {
      await api(`/jobs/${job.id}/cancel`, { method: 'POST', body: '{}' });
      await onCancelled();
    } catch (caught) {
      setFailure({ id: job.id, message: errorText(caught) });
    } finally {
      setBusy(false);
    }
  };
  return (
    <>
      <Button variant="secondary" leadingIcon={RiStopCircleLine} disabled={busy} onClick={cancel}>
        Cancel job
      </Button>
      {failure?.id === job.id && <Notice tone="error">Could not cancel: {failure.message}</Notice>}
    </>
  );
}

/**
 * One job: status, agent and model, then the Overview (coverage, rewards, results grid) and Traces
 * tabs (?tab=), with the job exportable as JSON. Polls until every run finished.
 */
export function JobDetailPage() {
  const [id] = useQueryParam('id');
  const [tab, setTab] = useQueryParam('tab');
  const { data: job, error, reload } = useApi<JobDetail>(id ? `/jobs/${id}` : null, 2000, isWorking);

  if (!id || error) {
    return (
      <EmptyState icon={RiRobot2Line} title={id ? 'Job not found' : 'No job selected'}>
        {error && <p className="mb-3">{error}</p>}
        <ButtonLink size="small" variant="secondary" href="/jobs/">
          Back to jobs
        </ButtonLink>
      </EmptyState>
    );
  }
  if (!job) return <Loading label={`Loading job ${id}`} />;

  const deadline = job.max_seconds === null ? '' : `, ${job.max_seconds}s deadline per run`;
  return (
    <>
      <PageHeader
        breadcrumb={[
          { label: 'Jobs', href: '/jobs/' },
          { label: <span className="font-mono">{job.id}</span> },
        ]}
        title={jobTitle(job)}
        description={`${job.agent} with ${job.model}, k=${job.repeats} on ${job.provider}${deadline}, created ${timeAgo(job.created_at)}`}
        actions={
          <>
            <StatusBadge status={job.status} />
            {(job.status === 'queued' || job.status === 'running') && (
              <CancelButton job={job} onCancelled={reload} />
            )}
            <JobExport job={job} />
          </>
        }
      />
      {job.status === 'cancelling' && (
        <Notice tone="warning" className="mb-4">
          Cancelled: queued runs are skipped; the {job.running} running finish and keep their results.
        </Notice>
      )}
      <Tabs
        selectedKey={tab ?? 'overview'}
        onSelectionChange={(key) => setTab(key === 'overview' ? null : String(key))}
      >
        <TabStrip aria-label="Job views">
          <Tab id="overview">Overview</Tab>
          <Tab id="traces" count={job.episode_count}>
            Traces
          </Tab>
        </TabStrip>
        <TabPanel id="overview">
          <JobOverview job={job} />
        </TabPanel>
        <TabPanel id="traces">
          <JobTraces job={job} />
        </TabPanel>
      </Tabs>
    </>
  );
}
