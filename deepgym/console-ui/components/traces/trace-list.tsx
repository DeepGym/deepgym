'use client';

import { useEffect } from 'react';
import { Button } from '@/components/affect/button-clean';
import { CodeBlock } from '@/components/affect/code-block-clean';
import { Pagination } from '@/components/affect/pagination-clean';
import { Card } from '@/components/ui/card';
import type { Paging } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { LoadError } from '@/components/ui/not-loaded';
import { Notice } from '@/components/ui/notice';
import { plural } from '@/lib/format';
import type { EnvironmentSummary, TracePage, TraceRow } from '@/lib/types';
import { cx } from '@/utils/cx';
import { SECTION, SECTION_TITLE } from './styles';
import { TraceRowCard } from './trace-card';
import type { Group, Sort, View } from './trace-list-options';
import { sections } from './trace-sections';
import { TracesTable } from './traces-table';

/**
 * Runs as pasted on a machine with nothing but DeepGym installed: its environment and its agent are
 * in the script. No gym that ships with DeepGym can be traced that way: the multi-turn ones are
 * desktops, which need a cloud sandbox. `tests/test_console_ui_trace_snippet.py` runs this text,
 * and its grader on wrong answers, so keep it free of escapes.
 */
const RECORD_SNIPPET = `from deepgym import Action, DeepGym, MultiTurnEnvironment
from deepgym.traces import AgentMeta

INVOICES = '''id,region,amount
1001,north,1200.50
1002,south,349.25
1003,west,980.00
'''

env = MultiTurnEnvironment(
    name='invoice_total',
    task='Write the sum of the amount column in invoices.csv to total.txt '
    'with two decimals, then send done.',
    files={'invoices.csv': INVOICES},
    final_verifier_code='''
import json, pathlib
out = pathlib.Path('total.txt')
ok = out.is_file() and out.read_text().split() == ['2529.75']
print(json.dumps({'score': float(ok), 'passed': ok}))
''',
)
script = iter([
    Action(action_type='bash', content='cat invoices.csv'),
    Action(
        action_type='bash',
        content='''awk -F, 'NR > 1 {s += $3} END {printf "%.2f", s}' invoices.csv > total.txt''',
    ),
    Action(action_type='done'),
])

# Your agent goes here: an observation in, the next action and the model
# messages behind it out (a scripted agent has none).
def policy(observation):
    return next(script), []

# mode='local' runs the actions on this machine with no sandbox.
# For an agent you do not trust, use a sandbox: mode='docker'.
dg = DeepGym(mode='local')
with dg.trace(env, AgentMeta(name='scripted')) as tr:
    obs = tr.start()
    while not tr.done:
        action, messages = policy(obs)
        obs = tr.step(action, messages).observation
    tr.score()`;

/** What a list of traces, or of runs that holds them, says it left out. */
type LeftOut = Pick<TracePage, 'conflicts' | 'unreadable' | 'unreadable_files'>;

/**
 * What the server stores but left out of the list, a line each: trace files and stored episodes it
 * could not read, and ids whose copies do not read as one trace.
 */
function leftOut({ conflicts, unreadable, unreadable_files: files }: LeftOut): string[] {
  const [hold, each] = unreadable.length === 1 ? ['holds a trace', 'It'] : ['hold traces', 'Each'];
  return [
    files > 0 &&
      `${plural(files, 'trace file')} could not be read and ${files === 1 ? 'is' : 'are'} not listed; the DeepGym server log names each one.`,
    // An episode's copy that does not read cannot say which trace it is of, so the trace may
    // still be listed from another copy: only the copy is known to be missing.
    unreadable.length > 0 &&
      `${plural(unreadable.length, 'stored episode')} ${hold} that could not be read: ${unreadable.join(', ')}. ${each} is listed only if another copy of it reads.`,
    // Ids that differ only in case each come as a conflict with the same sentence: it is said once.
    ...new Set(conflicts.map((conflict) => `Not listed: ${conflict.detail}`)),
  ].filter((line) => line !== false);
}

/** What a list left out, a line each in one notice; nothing while it loads or when it left out none. */
export function LeftOutNotice({ page }: { page: LeftOut | undefined }) {
  const missing = page ? leftOut(page) : [];
  if (missing.length === 0) return null;
  return (
    <Notice tone="warning">
      {missing.map((line) => (
        <span key={line} className="block">
          {line}
        </span>
      ))}
    </Notice>
  );
}

/** A new install: nothing recorded, nothing left out, and no filter hiding anything. */
export const isNewInstall = (page: TracePage, query: string) =>
  page.total === 0 && !query && leftOut(page).length === 0;

/** What a new install shows where its traces will be: how to record the first one. */
function RecordFirstTrace() {
  return (
    <Card>
      <EmptyState title="No traces recorded yet">
        Record an episode with dg.trace and it shows up here (from ~/.deepgym/traces, or $DEEPGYM_TRACES_DIR):
      </EmptyState>
      {/* The card's whole width, and a line too long for it wraps: none is cut at the edge. */}
      <CodeBlock code={RECORD_SNIPPET} filename="trace.py" language="python" showLineNumbers wrap />
    </Card>
  );
}

interface TraceSectionsProps {
  traces: TraceRow[];
  view: View;
  sort: Sort;
  group: Group;
  /** Set when `traces` is one server page of several. */
  paging?: Paging;
  /** The environments the server lists, whose kind says which cards show a screen. */
  environments: EnvironmentSummary[];
}

/** The traces in their order, under a heading for each group, as cards or as rows. */
function TraceSections({ traces, view, sort, group, paging, environments }: TraceSectionsProps) {
  return sections(traces, sort, group).map(({ label, traces: members }) => (
    <div key={label ?? ''} className={SECTION}>
      {label && (
        <h2 className={cx('flex items-baseline gap-2', SECTION_TITLE)}>
          {label}
          <span className="text-caption-1-regular text-text-tertiary tabular-nums">{members.length}</span>
        </h2>
      )}
      {view === 'grid' ? (
        // Each card is as tall as what it holds: one with a screen does not stretch its row.
        <ul className="grid grid-cols-[repeat(auto-fill,minmax(16rem,1fr))] items-start gap-3">
          {members.map((trace) => (
            <TraceRowCard key={trace.id} trace={trace} environments={environments} />
          ))}
        </ul>
      ) : (
        <Card flush>
          <TracesTable traces={members} paging={paging} />
        </Card>
      )}
    </div>
  ));
}

/** A list's last answer and the filters it answers. */
export interface Loaded {
  query: string;
  page: TracePage;
}

/** What a list of traces is asked for, however it loads them. */
export interface ListRequest {
  /** The filters, as the API takes them. */
  query: string;
  view: View;
  sort: Sort;
  group: Group;
  /** The environments the server lists, for the cards (`useEnvironments`); undefined while they load. */
  environments: EnvironmentSummary[] | undefined;
  onLoaded: (loaded: Loaded) => void;
  onClearFilters: () => void;
}

interface TraceListProps extends ListRequest {
  data: TracePage | undefined;
  error: string | undefined;
  /** Set when `data` is one server page of several. */
  paging?: Paging;
}

/** The traces as cards or rows, with each state where the traces would be. */
export function TraceList({
  data,
  error,
  paging,
  query,
  view,
  sort,
  group,
  environments,
  onLoaded,
  onClearFilters,
}: TraceListProps) {
  useEffect(() => {
    if (data) onLoaded({ query, page: data });
  }, [data, query, onLoaded]);
  const traces = data?.traces ?? [];
  // Cards wait for the environments' kinds, so no card grows a screen once they arrive.
  const shown = traces.length > 0 && (view !== 'grid' || environments !== undefined);

  return (
    <>
      <LeftOutNotice page={data} />
      <LoadError what="the traces" error={error} stale={Boolean(data)} />
      {((!data && !error) || (traces.length > 0 && !shown)) && <Loading label="Loading traces" />}
      {data?.total === 0 &&
        (isNewInstall(data, query) ? (
          <RecordFirstTrace />
        ) : (
          query && (
            <EmptyState title="No traces match these filters">
              <Button variant="secondary" size="sm" onClick={onClearFilters}>
                Clear filters
              </Button>
            </EmptyState>
          )
        ))}
      {shown && (
        <TraceSections
          traces={traces}
          view={view}
          sort={sort}
          group={group}
          paging={paging}
          environments={environments ?? []}
        />
      )}
      {view === 'grid' && paging && paging.pageCount > 1 && (
        <Pagination
          aria-label="Traces pages"
          page={paging.pageIndex + 1}
          pageCount={paging.pageCount}
          onPageChange={(page) => paging.onPageChange(page - 1)}
        />
      )}
    </>
  );
}
