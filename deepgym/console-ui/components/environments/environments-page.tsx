'use client';

import { useRouter } from 'next/navigation';
import { useEffect, useMemo, useRef, useState } from 'react';
import { TextField } from '@/components/affect/text-field-clean';
import { reportHref } from '@/components/qa/gate';
import { Card } from '@/components/ui/card';
import { ChoiceChips } from '@/components/ui/choice-chips';
import { FilterSelect } from '@/components/ui/filter-select';
import { Notice } from '@/components/ui/notice';
import { PageHeader } from '@/components/ui/page-header';
import { TextLink } from '@/components/ui/text-link';
import { useApi } from '@/lib/api';
import { matches } from '@/lib/format';
import { ENV_KINDS, type EnvironmentSummary, type QAReport } from '@/lib/types';
import { useHotkey } from '@/lib/use-hotkey';
import { usePhone } from '@/lib/use-phone';
import { useQueryParam } from '@/lib/use-query-param';
import { type EnvRow, EnvTable } from './env-table';
import { latestReports, tracesQuery, yourGyms } from './evidence';
import { envHref } from './link';
import { useAttempts } from './use-attempts';

/** The category filter's value for "every category". */
const ALL = 'all';

const countBy = (envs: EnvironmentSummary[], key: (env: EnvironmentSummary) => string) =>
  [...Map.groupBy(envs, key)]
    .map(([value, items]) => [value, items.length] as const)
    .toSorted(([a], [b]) => a.localeCompare(b));

interface Filters {
  kind: string | null;
  difficulty: string | null;
  domain: string | null;
  query: string;
}

/**
 * Whether the filters keep `row`. A gym outside the registry has no kind, level or category to
 * match, so a search alone keeps it.
 */
function kept({ id, env }: EnvRow, { kind, difficulty, domain, query }: Filters): boolean {
  if (!env) return !kind && !difficulty && !domain && matches(query, id);
  return (
    (!kind || env.kind === kind) &&
    (!difficulty || env.difficulty === difficulty) &&
    (!domain || env.domain === domain) &&
    matches(query, env.name, id, env.family, env.domain, ...env.tags)
  );
}

/**
 * Where a row opens: a registered gym's own page. A gym outside the registry has none: it opens its
 * runs, or its QA report when nothing ran it.
 */
const rowHref = ({ id, env, qa, attempts }: EnvRow): string =>
  env ? envHref(id) : !attempts?.length && qa ? reportHref(qa.environment) : `/traces/?${tracesQuery(id)}`;

/**
 * The catalog of your gyms, each with its tasks, level, family, QA gate, last judged run and a
 * sample trace: the registry's that are yours, then each gym outside the registry that your runs or
 * your QA reports name (`yourGyms`). One filter row: categories with counts, kind and level, then
 * search; all of them are kept in the URL, so Back from an environment finds the list as it was left.
 */
export function EnvironmentsPage() {
  const router = useRouter();
  const { data, error } = useApi<EnvironmentSummary[]>('/environments');
  const unregistered = useApi<string[]>('/unregistered');
  const qa = useApi<QAReport[]>('/qa');
  const { attempts, error: attemptsError } = useAttempts(data);
  const [savedQuery, saveQuery] = useQueryParam('q');
  // What was typed that the URL does not show yet, so typing never waits for the URL to change.
  const [draft, setDraft] = useState<string | null>(null);
  const query = draft ?? savedQuery ?? '';
  const [kind, setKind] = useQueryParam('kind');
  const [difficulty, setDifficulty] = useQueryParam('difficulty');
  const [domain, setDomain] = useQueryParam('domain');
  const [legacy] = useQueryParam('env');
  const search = useRef<HTMLInputElement>(null);
  useHotkey('/', () => search.current?.focus());

  // The URL decides what the field shows: a link that changes the search (the sidebar's link to
  // this list drops it) changes the field with it. Only a URL still catching up with the typing is
  // held off, which it is while it differs from what the field holds and the field has the focus.
  useEffect(() => {
    setDraft((typed) =>
      typed === (savedQuery ?? '') || document.activeElement !== search.current ? null : typed,
    );
  }, [savedQuery]);

  // Older links open ?env=<id>; an environment is its own page now.
  useEffect(() => {
    if (legacy) router.replace(envHref(legacy));
  }, [legacy, router]);

  const envs = data ?? [];
  const all = useMemo((): EnvRow[] => {
    // Until the registry loads, any gym would read as not registered.
    if (!data) return [];
    const byId = new Map(data.map((env) => [env.id, env]));
    const reports = qa.data && latestReports(qa.data, [...byId.keys()]);
    // The gyms the QA page and the Overview count: a gym outside the registry by the name its runs
    // or its QA report give it.
    return yourGyms(data, unregistered.data ?? [], qa.data ?? []).map((id) => ({
      id,
      env: byId.get(id) ?? null,
      qa: reports && (reports.get(id) ?? null),
      attempts: attempts?.get(id),
    }));
  }, [data, unregistered.data, qa.data, attempts]);
  const rows = useMemo(
    () => all.filter((row) => kept(row, { kind, difficulty, domain, query })),
    [all, kind, difficulty, domain, query],
  );

  // One replace: three setters in a row would each rebuild the URL from the same stale query.
  const clear = () => {
    setDraft('');
    router.replace('/environments/', { scroll: false });
  };

  // A link, so it opens in a new tab too. A phone's top bar has room for one short button, and this
  // is long: there it leads the page.
  const phone = usePhone();
  const add = <TextLink href="/environments/add/">Add environment</TextLink>;

  return (
    <>
      <PageHeader
        title="Environments"
        description="Tasks, QA gate and the latest judged run of each"
        actions={!phone && add}
      />
      <div className="flex flex-col gap-3">
        {phone && <div>{add}</div>}
        {/* One line where it all fits. The categories wrap, however many there are; the selects,
            the search and the count stay together and drop under them once their line is short. */}
        <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
          {all.length > 0 && (
            <ChoiceChips
              label="Category"
              options={[
                { value: ALL, label: 'All', count: all.length },
                ...countBy(envs, (env) => env.domain).map(([value, count]) => ({
                  value,
                  label: value,
                  count,
                })),
              ]}
              value={domain ?? ALL}
              onChange={(value) => setDomain(value === ALL ? null : value)}
            />
          )}
          <div className="flex min-w-0 grow basis-xl flex-wrap items-center gap-2">
            {/* Every kind, even one with no environment yet: filtering to it says so. */}
            <FilterSelect label="kinds" value={kind} options={[...ENV_KINDS]} onChange={setKind} />
            <FilterSelect
              label="levels"
              value={difficulty}
              options={countBy(envs, (env) => env.difficulty).map(([value]) => value)}
              onChange={setDifficulty}
            />
            {/* In the page, never in the header: a phone's top bar has room for one short button. */}
            <div className="min-w-48 flex-1 sm:max-w-64">
              <TextField
                ref={search}
                size="sm"
                type="search"
                placeholder="Search name, id, family or tag"
                aria-label="Search environments"
                value={query}
                onChange={(event) => {
                  setDraft(event.target.value);
                  saveQuery(event.target.value);
                }}
              />
            </div>
            <span className="ms-auto shrink-0 text-caption-1-regular tabular-nums text-text-tertiary">
              {rows.length} of {all.length}
            </span>
          </div>
        </div>
        {qa.error && (
          <Notice tone="error">
            Could not load QA reports ({qa.error}), so the QA gate column is blank.
          </Notice>
        )}
        {unregistered.error && (
          <Notice tone="error">
            Could not load the gyms you ran that are not registered ({unregistered.error}), so they are not
            listed.
          </Notice>
        )}
        {attemptsError && (
          <Notice tone="error">
            Could not load traces and runs ({attemptsError}), so the last judged run column is blank.
          </Notice>
        )}
        <Card flush>
          <EnvTable
            rows={rows}
            // Until the gyms not registered and the QA reports load, one may yet have a row.
            loading={!data || (!unregistered.data && !unregistered.error) || (!qa.data && !qa.error)}
            error={error}
            onOpen={(row) => router.push(rowHref(row))}
            onClear={all.length ? clear : undefined}
          />
        </Card>
      </div>
    </>
  );
}
