'use client';

import { useId, useState } from 'react';
import { Button } from '@/components/affect/button-clean';
import { SegmentedControl } from '@/components/affect/segmented-control-clean';
import { Metric, MetricStrip } from '@/components/ui/metric-strip';
import { LoadError, NotLoaded } from '@/components/ui/not-loaded';
import { Notice } from '@/components/ui/notice';
import { PageHeader } from '@/components/ui/page-header';
import { Stat } from '@/components/ui/stat';
import { StatusBadge } from '@/components/ui/status-badge';
import { api, errorText, useApi } from '@/lib/api';
import { formatPercent, formatScore, timeAgo } from '@/lib/format';
import { isWorking, jobTitle, usageRecorded, withEpisodes } from '@/lib/job-stats';
import type { JobDetail } from '@/lib/types';
import { useQueryParam, useUrlTab } from '@/lib/use-query-param';
import { JobExport } from './job-export';
import { JobOverview } from './job-overview';
import { JobTraces } from './job-traces';
import { JobUsage } from './job-usage';
import { VerdictStrip } from './verdict-strip';

const HINT = 'text-caption-1-regular text-text-tertiary';
/** Under a rate or a mean with nothing behind it: "0 of 0 graded" would read as a result. */
const NONE_GRADED = 'no run graded';

/**
 * The job's headline, above every tab's panel, as four cards: what ran (the model, its agent, k and
 * where), the verdict strip with how many runs finished while any did not, then pass@1 and the
 * mean score over graded runs only (a dash while there is none). Runs without a verdict are
 * counted apart, in the strip, and never as a zero or a failure. What ran is here and not in the
 * top bar, whose line of facts is cut on a narrow window and left out on a phone.
 */
function Headline({ job }: { job: JobDetail }) {
  // What is left to say of the runs: a job with every run finished says nothing more. A cancelled
  // run is not a finished one, here as in the strip, which draws it with the runs not finished.
  const rest = (['running', 'queued', 'cancelled'] as const)
    .filter((state) => job[state] > 0)
    .map((state) => `${job[state]} ${state}`)
    .join(', ');
  return (
    <MetricStrip>
      <Metric label="Model">
        <span className="font-mono">{job.model}</span>
        <span className={HINT}>
          {job.agent}, k={job.repeats} on {job.provider}
          {job.max_seconds !== null && `, ${job.max_seconds}s deadline per run`}
        </span>
      </Metric>
      <Metric label="Verdicts">
        <VerdictStrip totals={withEpisodes(job, job.episodes)} className="w-36" />
        {rest && (
          <span className={`${HINT} tabular-nums`}>
            {job.finished}/{job.episode_count} runs finished, {rest}
          </span>
        )}
      </Metric>
      <Stat
        label="pass@1"
        value={formatPercent(job.pass_at_1)}
        note={job.judged ? `${job.passed} of ${job.judged} graded` : NONE_GRADED}
      />
      <Stat
        label="Mean score"
        value={formatScore(job.mean_score)}
        note={job.judged ? `over ${job.judged} graded` : NONE_GRADED}
      />
    </MetricStrip>
  );
}

const TABS = [
  { value: 'traces', label: 'Traces' },
  { value: 'overview', label: 'Overview' },
  { value: 'usage', label: 'Usage' },
] as const;

/**
 * One job: its headline, then the Traces (cards or a table), Overview (coverage, scores, results
 * grid) and Usage (tokens and cost) tabs (?tab=), with the job exportable as JSON. Usage is a tab
 * once the job recorded any: until then it would be a page of one line. Polls until every run
 * finished; a refresh that fails keeps what loaded last.
 */
export function JobDetailPage() {
  const [id] = useQueryParam('id');
  const {
    data: job,
    error,
    notFound,
    reload,
  } = useApi<JobDetail>(id ? `/jobs/${encodeURIComponent(id)}` : null, 2000, isWorking);
  const tabs = TABS.filter((item) => item.value !== 'usage' || (job && usageRecorded(job)));
  const [current, setTab] = useUrlTab('tab', tabs);
  const [cancelling, setCancelling] = useState(false);
  // Kept with the job it was for, since the page stays mounted when ?id= changes.
  const [cancelError, setCancelError] = useState<{ id: string; message: string }>();
  const panelId = useId();

  if (!job || notFound) {
    return (
      <NotLoaded
        title="Job"
        list={{ label: 'Jobs', href: '/jobs/' }}
        id={id}
        error={error}
        notFound={notFound}
      />
    );
  }

  const cancel = async () => {
    setCancelling(true);
    setCancelError(undefined);
    try {
      await api(`/jobs/${job.id}/cancel`, { method: 'POST', body: '{}' });
      await reload();
    } catch (caught) {
      setCancelError({ id: job.id, message: errorText(caught) });
    } finally {
      setCancelling(false);
    }
  };

  const cancellable = job.status === 'queued' || job.status === 'running';
  return (
    <>
      <PageHeader
        breadcrumb={[
          { label: 'Jobs', href: '/jobs/' },
          { label: <span className="font-mono">{job.id}</span> },
        ]}
        title={jobTitle(job)}
        description={`Created ${timeAgo(job.created_at)}`}
        actions={
          <>
            <StatusBadge status={job.status} />
            {cancellable && (
              <Button variant="secondary" size="sm" disabled={cancelling} onClick={cancel}>
                Cancel job
              </Button>
            )}
            <JobExport job={job} />
          </>
        }
        tabs={
          <SegmentedControl
            variant="underline"
            kind="tabs"
            aria-label="Job views"
            options={tabs.map((item) => ({
              ...item,
              controls: panelId,
              count: item.value === 'traces' ? job.episode_count : undefined,
            }))}
            value={current.value}
            onChange={setTab}
          />
        }
      />
      <LoadError what="this job" error={error} stale className="mb-3" />
      {/* Said while there is still something to cancel: not once the job ended, or is cancelling after all. */}
      {cancellable && cancelError?.id === job.id && (
        <Notice tone="error" className="mb-3">
          Could not cancel: {cancelError.message}
        </Notice>
      )}
      {job.status === 'cancelling' && (
        <Notice tone="warning" className="mb-3">
          Cancelled: queued runs are skipped; runs that already started finish and keep their results.
        </Notice>
      )}
      <Headline job={job} />
      <div role="tabpanel" id={panelId} aria-label={current.label} className="mt-3">
        {current.value === 'traces' && <JobTraces job={job} />}
        {current.value === 'overview' && <JobOverview job={job} />}
        {current.value === 'usage' && <JobUsage job={job} />}
      </div>
    </>
  );
}
