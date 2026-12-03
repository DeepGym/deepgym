'use client';

import { useState } from 'react';
import { PageHeader } from '@/components/ui/page-header';
import { useApi } from '@/lib/api';
import type { TracePage } from '@/lib/types';
import { usePagedApi } from '@/lib/use-paged-api';
import { useQueryLists } from '@/lib/use-query-param';
import { useEnvironments } from './trace-card';
import { TraceFilters } from './trace-filters';
import { isNewInstall, type ListRequest, type Loaded, TraceList } from './trace-list';
import { accepted, FILTER_NAMES, useGroup, useSort, useView } from './trace-list-options';

/** How often the list is asked for again, so episodes still running appear and finish in it. */
const POLL_MS = 5000;

/** The default order is the server's own, newest first, so it loads a page at a time. */
function PagedTraces(props: ListRequest) {
  const { data, error, paging } = usePagedApi<TracePage>('/traces', POLL_MS, props.query);
  return <TraceList {...props} data={data} error={error} paging={paging} />;
}

/**
 * Any other order, or a grouping. The API has no sort parameter and returns every matching trace
 * when it is given no limit, so all of them are fetched and ordered here: ordering one page would
 * misplace the rest.
 */
function AllTraces(props: ListRequest) {
  // ponytail: draws every matching trace at once. A server sort parameter would let this list page
  // like the default order does.
  const path = props.query ? `/traces?${props.query}` : '/traces';
  const { data, error } = useApi<TracePage>(path, POLL_MS);
  return <TraceList {...props} data={data} error={error} />;
}

/**
 * Every trace dg.trace recorded, as a grid of cards or a table, with its filters, order, grouping
 * and view kept in the URL. Polls, so episodes still running appear and finish here.
 */
export function TracesPage() {
  const [inUrl, setFilters] = useQueryLists(FILTER_NAMES);
  const filters = accepted(inUrl);
  const [view] = useView();
  const [sort] = useSort();
  const [group] = useGroup();
  // Asked for beside the list and not after it: the cards wait for it.
  const environments = useEnvironments(view === 'grid');
  // Kept above the lists, so the filter row and its count outlive a change of list.
  const [loaded, setLoaded] = useState<Loaded>();
  const query = new URLSearchParams(
    FILTER_NAMES.flatMap((name) => filters[name].map((value) => [name, value])),
  ).toString();
  // Each list has its own data hook, so only the request it needs is ever made.
  const List = sort === 'newest' && group === 'none' ? PagedTraces : AllTraces;
  const page = loaded?.query === query ? loaded.page : undefined;

  return (
    <>
      <PageHeader
        title="Traces"
        description="Recorded agent episodes: every message, action and screen, with provenance and the verdict."
      />
      <div className="flex flex-col gap-4">
        {/* A new install has nothing to filter, order or lay out. */}
        {!(page && isNewInstall(page, query)) && (
          <TraceFilters
            value={filters}
            onChange={setFilters}
            // Facets cover every trace whatever the filters, so the last answer's still hold.
            facets={loaded?.page.facets}
            total={page?.total}
          />
        )}
        <List
          query={query}
          view={view}
          sort={sort}
          group={group}
          environments={environments}
          onLoaded={setLoaded}
          onClearFilters={() => setFilters({})}
        />
      </div>
    </>
  );
}
