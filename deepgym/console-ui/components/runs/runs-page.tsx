'use client';

import { useRouter } from 'next/navigation';
import { Button } from '@/components/affect/button-clean';
import { SegmentedControl } from '@/components/affect/segmented-control-clean';
import { compareHref } from '@/components/compare/compare';
import { Card } from '@/components/ui/card';
import { FilterChip } from '@/components/ui/filter-chip';
import { FilterSelect } from '@/components/ui/filter-select';
import { LoadError } from '@/components/ui/not-loaded';
import { PageHeader } from '@/components/ui/page-header';
import { RangeControl, useRange } from '@/components/ui/range-control';
import { useApi } from '@/lib/api';
import { plural } from '@/lib/format';
import { RANGES } from '@/lib/stats';
import { RUN_PROVIDERS, type RunPage, type RunStats } from '@/lib/types';
import { useHotkey } from '@/lib/use-hotkey';
import { usePagedApi } from '@/lib/use-paged-api';
import { usePhone } from '@/lib/use-phone';
import { useQueryParam } from '@/lib/use-query-param';
import { NewRunDialog } from './new-run-dialog';
import { ErrorTypes, KpiTiles, ScoreDistribution } from './run-stats';
import { RunsTable } from './runs-table';

/** The API's statuses. Its "failed" is a run that stopped on an error, which nothing judged. */
const STATUSES = [
  { value: 'all', label: 'All' },
  { value: 'queued', label: 'Queued' },
  { value: 'running', label: 'Running' },
  { value: 'completed', label: 'Completed' },
  { value: 'failed', label: 'Errored' },
];

/**
 * Stats for the chosen window (?range=) with deltas, and the runs table, a server page at a time,
 * with status, provider, environment and eval-group filters, plus the New run dialog (?new=).
 */
export function RunsPage() {
  const router = useRouter();
  const [status, setStatus] = useQueryParam('status');
  const [provider, setProvider] = useQueryParam('provider');
  const [environment, setEnvironment] = useQueryParam('environment');
  const [group, setGroup] = useQueryParam('group');
  const [newRun, setNewRun] = useQueryParam('new');
  useHotkey('n', () => setNewRun('1'), newRun === null);

  const [range, setRange] = useRange();

  const filters = new URLSearchParams();
  if (status) filters.set('status', status);
  if (provider) filters.set('provider', provider);
  if (environment) filters.set('environment', environment);
  if (group) filters.set('group_id', group);
  const { data, error, paging } = usePagedApi<RunPage>('/runs', 2500, filters.toString());
  // An eval group is one batch, so its stats cover all of it rather than a time window.
  const { data: stats, error: statsError } = useApi<RunStats>(
    `/runs/stats?${filters}${group ? '' : `&hours=${RANGES[range]}`}`,
    5000,
  );

  // A phone's top bar has room for the one button, so there the period and the way to a comparison
  // are the first row of the page.
  const phone = usePhone();
  const period = !group && <RangeControl value={range} onChange={setRange} fullWidth={phone} />;
  // The eval being filtered on becomes the baseline.
  const compare = (
    <Button variant="secondary" size="sm" onClick={() => router.push(compareHref(group))}>
      {group ? 'Compare this eval' : 'Compare evals'}
    </Button>
  );

  return (
    <>
      <PageHeader
        title="Runs"
        description="Score a solution, or a reference, against one environment or a small eval. Updates live."
        actions={
          <>
            {!phone && period}
            {!phone && compare}
            <Button size="sm" onClick={() => setNewRun('1')}>
              New run
            </Button>
          </>
        }
      />
      <div className="flex flex-col gap-3">
        {phone && (
          <div className="flex items-center gap-2">
            {period && <div className="min-w-0 flex-1">{period}</div>}
            {compare}
          </div>
        )}
        {/* A refresh that fails keeps the last totals shown under it. */}
        <LoadError what="the run totals" error={statsError} stale={Boolean(stats)} />
        <KpiTiles stats={stats} range={group ? null : range} />
        {/* Totals that did not load have no chart to draw, and nothing is still loading. */}
        {(stats || !statsError) && (
          <div className="grid grid-cols-1 items-start gap-3 lg:grid-cols-2">
            <ScoreDistribution bins={stats?.score_bins} />
            <ErrorTypes errorTypes={stats?.error_types} />
          </div>
        )}
        {/* The same for the list: its last rows stay shown under the reason. */}
        {data && <LoadError what="the runs" error={error} stale />}
        <Card flush>
          <div className="flex flex-wrap items-center gap-2 p-3">
            <SegmentedControl
              aria-label="Status"
              size="sm"
              options={STATUSES}
              value={status ?? 'all'}
              onChange={(next) => setStatus(next === 'all' ? null : next)}
            />
            <FilterSelect label="providers" value={provider} options={RUN_PROVIDERS} onChange={setProvider} />
            {environment && <FilterChip label={environment} onClear={() => setEnvironment(null)} />}
            {group && <FilterChip label={`eval ${group}`} onClear={() => setGroup(null)} />}
            {/* No count before the runs arrive: "0 runs" would be a claim. */}
            {data && (
              <span className="ms-auto text-caption-1-medium text-text-tertiary tabular-nums">
                {plural(data.total, 'run')}
              </span>
            )}
          </div>
          <RunsTable
            runs={data?.runs}
            paging={paging}
            error={error}
            onOpen={(run) => router.push(`/runs/detail/?id=${run.id}`)}
          />
        </Card>
      </div>
      <NewRunDialog
        open={newRun !== null}
        initialEnv={newRun && newRun !== '1' ? newRun : null}
        onClose={() => setNewRun(null)}
        onCreated={(created) =>
          created.length === 1
            ? router.push(`/runs/detail/?id=${created[0].id}`)
            : router.replace(`/runs/?group=${created[0].group_id}`)
        }
      />
    </>
  );
}
