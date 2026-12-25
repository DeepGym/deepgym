'use client';

import { useRouter } from 'next/navigation';
import { useState } from 'react';
import { Button } from '@/components/affect/button-clean';
import { GymSteps } from '@/components/environments/gym-steps';
import { coverageRows } from '@/components/qa/coverage';
import { ErrorTypes, ScoreDistribution } from '@/components/runs/run-stats';
import { Card } from '@/components/ui/card';
import { Loading } from '@/components/ui/loading';
import { LoadError } from '@/components/ui/not-loaded';
import { Notice } from '@/components/ui/notice';
import { PageHeader } from '@/components/ui/page-header';
import { RangeControl, type StatsWindow } from '@/components/ui/range-control';
import { useApi } from '@/lib/api';
import { DEFAULT_RANGE, parseRange, RANGES, type Range } from '@/lib/stats';
import type { EnvironmentSummary, QAReport, RunStats, TracePage } from '@/lib/types';
import { usePhone } from '@/lib/use-phone';
import { useQueryParam } from '@/lib/use-query-param';
import { EnvHealth } from './env-health';
import { EnvironmentList } from './environment-list';
import { OverviewStats } from './overview-stats';
import { QAGateCard } from './qa-gate-card';
import { COUNTED_TRACES, RecentTraces } from './recent-traces';

const PERIODS: readonly StatsWindow[] = [...(Object.keys(RANGES) as Range[]), 'all'];

const statsPath = (period: StatsWindow) =>
  period === 'all' ? '/runs/stats' : `/runs/stats?hours=${RANGES[period]}`;

/** The last value that was not undefined, so a refetch for another period keeps the page filled. */
function useLast<T>(value: T | undefined): T | undefined {
  const [last, setLast] = useState(value);
  if (value !== undefined && value !== last) setLast(value);
  return value ?? last;
}

/**
 * Home: four headline facts, the newest traces with the QA gate beside them, then how a period's
 * runs scored and the errors they hit, and each environment's runs in it (?range=). With no period in the URL it shows the last 7 days,
 * or every run when those 7 days are empty, so the page opens on data whenever there is any. A
 * period picked by hand is always written to the URL, the 7 days too: left to the default, an empty
 * week could never be picked. Until the first run there is no period to pick, and the environments
 * stand where their runs will be. A new install gets the way to a first gym instead.
 *
 * The sections are laid out by the room the page has, not the window: the QA gate stands beside
 * the traces only where both fit without cutting a name, and goes under them otherwise.
 */
export function OverviewPage() {
  const router = useRouter();
  const [param, setParam] = useQueryParam('range');
  const chosen: StatsWindow | null = param === null ? null : param === 'all' ? 'all' : parseRange(param);
  const ever = useApi<RunStats>('/runs/stats', 5000);
  const recent = useApi<RunStats>(chosen === 'all' ? null : statsPath(chosen ?? DEFAULT_RANGE), 5000);
  const qa = useApi<QAReport[]>('/qa', 15_000);
  const traces = useApi<TracePage>(`/traces?limit=${COUNTED_TRACES}`, 5000);
  const environments = useApi<EnvironmentSummary[]>('/environments', 15_000);
  const unregistered = useApi<string[]>('/unregistered', 15_000);
  // Each gym of yours with its newest report, as the QA page counts and lists them.
  const gyms =
    qa.data &&
    environments.data &&
    unregistered.data &&
    coverageRows(environments.data, unregistered.data, qa.data);
  const reports = gyms?.flatMap((row) => (row.report ? [row.report] : []));
  const gymsError = qa.error ?? environments.error ?? unregistered.error;
  // A list that loaded stays when a refresh fails, and one line above the cards says why. A card
  // says it itself only while it has loaded nothing.
  const refreshError = (traces.data && traces.error) ?? (gyms && gymsError);

  const emptyDefault = chosen === null && recent.data?.current.runs === 0;
  const period: StatsWindow = chosen ?? (emptyDefault && ever.data?.current.runs ? 'all' : DEFAULT_RANGE);
  const stats = useLast(period === 'all' ? ever.data : recent.data);
  const statsError = ever.error ?? recent.error;
  const loaded = Boolean(stats && ever.data && reports && traces.data);
  const failed = Boolean(statsError ?? gymsError ?? traces.error);
  const noRuns = ever.data?.current.runs === 0;
  const isNew = loaded && noRuns && qa.data?.length === 0 && traces.data?.total === 0;
  const environmentList = (
    <EnvironmentList
      environments={environments.data}
      error={environments.data ? undefined : environments.error}
    />
  );
  // A phone's top bar has room for the one button, so there the period is the first row of the page.
  const phone = usePhone();
  const range = !noRuns && (
    <RangeControl value={period} options={PERIODS} onChange={setParam} fullWidth={phone} />
  );

  return (
    <>
      <PageHeader
        title="Overview"
        actions={
          <>
            {!phone && range}
            {/* Top bar actions are small (DESIGN.md, section 4): the content leads, not its button. */}
            <Button variant="primary" size="sm" onClick={() => router.push('/runs/?new=1')}>
              New run
            </Button>
          </>
        }
      />
      <LoadError what="the overview" error={refreshError} stale className="mb-3" />
      {isNew ? (
        <div className="@container flex flex-col gap-3">
          <GymSteps />
          {environmentList}
        </div>
      ) : !loaded && !failed ? (
        <Card>
          <Loading label="Loading overview" />
        </Card>
      ) : (
        <div className="@container flex flex-col gap-3">
          {phone && range}
          {statsError && <Notice tone="error">Could not load run totals: {statsError}</Notice>}
          <OverviewStats stats={stats} gyms={gyms} />
          <div className="grid grid-cols-1 gap-3 @min-[66rem]:grid-cols-[minmax(0,1fr)_24rem]">
            <RecentTraces page={traces.data} error={traces.data ? undefined : traces.error} />
            <QAGateCard reports={reports} error={gyms ? undefined : gymsError} />
          </div>
          {/* How the period's runs scored and broke, beside each other where both fit. */}
          {stats && !noRuns && (
            <div className="grid grid-cols-1 items-start gap-3 @min-[48rem]:grid-cols-2">
              <ScoreDistribution bins={stats.score_bins} />
              <ErrorTypes errorTypes={stats.error_types} />
            </div>
          )}
          {/* Traces without a gym of yours registered leave no list to show, never an empty one. */}
          {noRuns ? (
            environments.data?.length !== 0 && environmentList
          ) : (
            <EnvHealth environments={stats?.environments} error={statsError} />
          )}
        </div>
      )}
    </>
  );
}
