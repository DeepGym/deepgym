'use client';

import { useRouter } from 'next/navigation';
import { useEffect, useMemo, useState } from 'react';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { LoadError } from '@/components/ui/not-loaded';
import { PageHeader } from '@/components/ui/page-header';
import { useApi } from '@/lib/api';
import type { EnvironmentSummary, QAReport } from '@/lib/types';
import { oneOf, useQueryParam } from '@/lib/use-query-param';
import { COVERAGE_FILTERS, COVERAGE_LABEL, coverageRows } from './coverage';
import { reportHref } from './gate';
import { StatusTable } from './status-table';

const COMMAND = 'font-mono text-text-primary';

/** The statuses that are not a pass or a failure, each in plain words. */
function Terms() {
  return (
    <dl className="mb-3 grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1 text-caption-1-regular text-text-secondary">
      <dt className="text-text-primary">{COVERAGE_LABEL.inconclusive}</dt>
      <dd>A check ran but could not decide, or no check tried a shortcut. Not a pass and not a failure.</dd>
      <dt className="text-text-primary">{COVERAGE_LABEL.skip}</dt>
      <dd>QA could not check this environment, so no check ran. Not a pass. Its row says why.</dd>
      <dt className="text-text-primary">{COVERAGE_LABEL.unchecked}</dt>
      <dd>
        No QA report yet. Check one with <code className={COMMAND}>deepgym qa &lt;name&gt;</code>, or with{' '}
        <code className={COMMAND}>deepgym qa &lt;folder&gt;</code> if it is not registered.
      </dd>
    </dl>
  );
}

/**
 * `value` as the object it was for as long as it says the same. A poll answers with a new copy of
 * a list that did not change, and a table handed new rows goes back to its first page.
 */
function useUnchanged<T>(value: T): T {
  const [kept, setKept] = useState(value);
  const same = kept === value || JSON.stringify(kept) === JSON.stringify(value);
  // Set while rendering, so the change shows at once and the next poll is compared with it.
  if (!same) setKept(value);
  return same ? kept : value;
}

/**
 * The QA status of every gym of yours: the ones `deepgym qa` reported on, and the ones it never
 * checked. A row opens its environment's report. Nothing is listed until the reports and both lists
 * of gyms loaded: any of them alone would count gyms as checked, or as not checked, that are not.
 */
export function QAPage() {
  const router = useRouter();
  const reports = useApi<QAReport[]>('/qa', 15_000);
  const envs = useApi<EnvironmentSummary[]>('/environments', 15_000);
  const unregistered = useApi<string[]>('/unregistered', 15_000);
  const [show, setShow] = useQueryParam('show');
  const [legacy] = useQueryParam('env');

  // Older links open ?env=<environment>; a report is its own page now.
  useEffect(() => {
    if (legacy) router.replace(reportHref(legacy));
  }, [legacy, router]);

  const listed = useUnchanged(reports.data);
  const registry = useUnchanged(envs.data);
  const outside = useUnchanged(unregistered.data);
  const rows = useMemo(
    () => (listed && registry && outside ? coverageRows(registry, outside, listed) : undefined),
    [listed, registry, outside],
  );
  const failed = reports.error ?? envs.error ?? unregistered.error;

  return (
    <>
      <PageHeader
        title="QA"
        description="Whether each environment is fit to train on: its reference solution passes, and an empty answer or a shortcut earns nothing."
      />
      <LoadError what="QA reports" error={reports.error} stale={Boolean(rows)} className="mb-3" />
      <LoadError what="environments" error={envs.error} stale={Boolean(rows)} className="mb-3" />
      <LoadError
        what="gyms not registered"
        error={unregistered.error}
        stale={Boolean(rows)}
        className="mb-3"
      />
      {rows?.length ? (
        <>
          <Terms />
          <StatusTable
            rows={rows}
            filter={oneOf(COVERAGE_FILTERS, show)}
            onFilter={(next) => setShow(next === 'all' ? null : next)}
          />
        </>
      ) : rows ? (
        <EmptyState title="No QA reports yet">
          <span>
            Run <code className={COMMAND}>deepgym qa &lt;folder&gt;</code> to check a gym of yours.
          </span>
        </EmptyState>
      ) : (
        !failed && <Loading label="Loading QA reports" />
      )}
    </>
  );
}
