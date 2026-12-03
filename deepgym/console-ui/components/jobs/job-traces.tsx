'use client';

import { RiArrowDownSLine } from '@remixicon/react';
import { useEffect, useState } from 'react';
import { Button } from '@/components/affect/button-clean';
import { DropdownMenu } from '@/components/affect/dropdown-menu-clean';
import { SegmentedControl } from '@/components/affect/segmented-control-clean';
import { TextField } from '@/components/affect/text-field-clean';
import { Card } from '@/components/ui/card';
import { CountFilter } from '@/components/ui/count-filter';
import { EmptyState } from '@/components/ui/empty-state';
import {
  isComputerUse,
  sortEpisodes,
  TRACE_FILTERS,
  TRACE_SORTS,
  type TraceFilter,
  type TraceSort,
  traceShown,
  withEpisodes,
} from '@/lib/job-stats';
import type { JobDetail } from '@/lib/types';
import { oneOf, useQueryParam } from '@/lib/use-query-param';
import { EpisodeCard } from './trace-card';
import { type EpisodeRow, episodeRows, TraceList } from './trace-list';
import { VerdictStrip } from './verdict-strip';

/** The strip's words: "not finished" is a run still queued or running, or one that was cancelled. */
const FILTER_LABEL: Record<TraceFilter, string> = {
  all: 'All',
  pass: 'Passed',
  partial: 'Partial',
  fail: 'Failed',
  'no-verdict': 'No verdict',
  pending: 'Not finished',
};

const SORTS: { value: TraceSort; label: string }[] = [
  { value: 'environment', label: 'Environment order' },
  { value: 'score', label: 'Lowest score first' },
  { value: 'duration', label: 'Longest first' },
  { value: 'newest', label: 'Newest first' },
];

const VIEWS = [
  { value: 'grid', label: 'Grid' },
  { value: 'list', label: 'List' },
];

/** How long the search text rests before the address takes it, so typing is not one address change per key. */
const SEARCH_REST_MS = 300;

interface TraceGroupsProps {
  job: JobDetail;
  /** The runs to show, in their order. */
  rows: EpisodeRow[];
  /** Each environment's cards under its name and its own strip, or every card in one list with neither. */
  grouped: boolean;
}

/** The runs as cards, each opening its trace: one list, or a list per environment (`grouped`). */
function TraceGroups({ job, rows, grouped }: TraceGroupsProps) {
  const groups: [string | null, EpisodeRow[]][] = grouped
    ? [...Map.groupBy(rows, (row) => row.environment)]
    : [[null, rows]];
  const screen = isComputerUse(job);
  return (
    <div className="flex flex-col gap-4">
      {groups.map(([environment, episodes]) => {
        const stats = job.environment_stats.find((item) => item.environment === environment);
        return (
          <section key={environment ?? ''} className="flex flex-col gap-2">
            {stats && (
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                <h2 className="font-mono text-section-title text-text-primary">{environment}</h2>
                <VerdictStrip
                  totals={withEpisodes(
                    stats,
                    job.episodes.filter((episode) => episode.environment === environment),
                  )}
                  className="w-32"
                />
              </div>
            )}
            <ul
              aria-label={environment ? `Runs of ${environment}` : 'Runs'}
              className="grid grid-cols-[repeat(auto-fill,minmax(16rem,1fr))] gap-3"
            >
              {episodes.map((episode) => (
                <EpisodeCard key={episode.id} episode={episode} screen={screen} />
              ))}
            </ul>
          </section>
        );
      })}
    </div>
  );
}

/**
 * How the tab is set, all of it in the URL, so a refresh or a pasted link shows the same list: the
 * view (?view=list), the outcome (?status=), the search (?q=), and how the cards are sorted and
 * grouped (?sort=, ?group=). A choice that is the default leaves the address without it.
 */
function useTraceView() {
  const [view, setView] = useQueryParam('view');
  const [status, setStatus] = useQueryParam('status');
  const [sortBy, setSortBy] = useQueryParam('sort');
  const [group, setGroup] = useQueryParam('group');
  const [q, setQ] = useQueryParam('q');
  // The field keeps what is typed, so the list follows each key; the address takes it once the typing rests.
  const [query, setQuery] = useState(q ?? '');
  useEffect(() => {
    if (query === (q ?? '')) return;
    const timer = setTimeout(() => setQ(query), SEARCH_REST_MS);
    return () => clearTimeout(timer);
  }, [query, q, setQ]);
  return {
    list: view === 'list',
    filter: oneOf(TRACE_FILTERS, status),
    sort: oneOf(TRACE_SORTS, sortBy),
    grouped: group === 'environment',
    query,
    setList: (list: boolean) => setView(list ? 'list' : null),
    setFilter: (filter: TraceFilter) => setStatus(filter === 'all' ? null : filter),
    setSort: (sort: TraceSort) => setSortBy(sort === 'environment' ? null : sort),
    setGrouped: (grouped: boolean) => setGroup(grouped ? 'environment' : null),
    setQuery,
  };
}

/**
 * Every run of the job, as a grid of cards or as a table: filter by outcome, search, and sort and
 * group the cards from one menu. The table has one way to sort, its headers, from the job's own
 * order. Each run opens its trace. Each outcome is its own filter: a partial run and a run without
 * a verdict are never counted with the failures.
 */
export function JobTraces({ job }: { job: JobDetail }) {
  const { list, filter, sort, grouped, query, setList, setFilter, setSort, setGrouped, setQuery } =
    useTraceView();

  const rows = episodeRows(job);
  const shown = sortEpisodes(
    rows.filter((row) => traceShown(row, filter, query)),
    list ? 'environment' : sort,
  );
  const empty = <EmptyState title="No runs match">Change the status filter or the search.</EmptyState>;

  return (
    <div className="flex flex-col gap-3">
      {/* One row down to a 1280 window: the filter, how the cards are arranged, the search, the view. */}
      <div className="flex flex-wrap items-center gap-2">
        <CountFilter
          label="Status"
          // Each outcome with how many of the runs the search leaves have it, so the chosen
          // filter's count is the number of runs listed and the row needs no second count.
          options={TRACE_FILTERS.map((value) => ({
            value,
            label: FILTER_LABEL[value],
            count: rows.filter((row) => traceShown(row, value, query)).length,
          }))}
          value={filter}
          onChange={setFilter}
        />
        {!list && (
          <DropdownMenu
            aria-label="Sort and group"
            items={[
              ...SORTS.map(({ value, label }) => ({
                label,
                checked: value === sort,
                onSelect: () => setSort(value),
              })),
              // The one way to group the cards: on or off, with any sort.
              {
                label: 'Group by environment',
                type: 'checkbox',
                checked: grouped,
                divider: true,
                onSelect: () => setGrouped(!grouped),
              },
            ]}
            trigger={({ triggerProps }) => (
              <Button variant="secondary" size="sm" iconRight={<RiArrowDownSLine />} {...triggerProps}>
                {SORTS.find((item) => item.value === sort)?.label}
                {grouped && ', grouped'}
              </Button>
            )}
          />
        )}
        {/* The wrapper holds the least width: the field sets its own to none, and would shrink to a sliver. */}
        <div className="max-w-56 min-w-40 flex-1">
          <TextField
            size="sm"
            aria-label="Search traces"
            placeholder="Search environment, error or trace"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
        </div>
        {/* The toggle ends the row: the wrapper takes the room, since the part sets its own margin. */}
        <div className="ms-auto">
          <SegmentedControl
            aria-label="View"
            size="sm"
            options={VIEWS}
            value={list ? 'list' : 'grid'}
            onChange={(next) => setList(next === 'list')}
          />
        </div>
      </div>
      {list ? (
        <Card flush>
          <TraceList rows={shown} empty={empty} />
        </Card>
      ) : shown.length === 0 ? (
        empty
      ) : (
        <TraceGroups job={job} rows={shown} grouped={grouped} />
      )}
    </div>
  );
}
