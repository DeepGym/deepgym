'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { useEffect, useState } from 'react';
import { CodeBlock } from '@/components/affect/code-block-clean';
import { Card } from '@/components/ui/card';
import { CommandLine } from '@/components/ui/command-line';
import { DataTable, NAME_CELL } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { FilterSelect } from '@/components/ui/filter-select';
import { Loading } from '@/components/ui/loading';
import { NameLine } from '@/components/ui/name-column';
import { TableLoadError } from '@/components/ui/not-loaded';
import { PageHeader } from '@/components/ui/page-header';
import { VerdictBadge } from '@/components/ui/status-badge';
import { useApi } from '@/lib/api';
import { formatScore, plural, timeAgo } from '@/lib/format';
import { EPISODE_VERDICTS, type EpisodeDetail, type EpisodePage, type EpisodeSummary } from '@/lib/types';
import { usePagedApi } from '@/lib/use-paged-api';
import { usePhone } from '@/lib/use-phone';
import { useQueryParam } from '@/lib/use-query-param';
import { cx } from '@/utils/cx';
import { EpisodeReplay } from './episode-replay';

/**
 * Runs as pasted on a machine with nothing but DeepGym installed: its environment and its agent are
 * in the script. It records through a trace, so a step that no step verifier graded has no reward
 * in the replay, and the episode is listed under Traces too. `tests/test_console_ui_snippet.py`
 * runs this text, and its grader on wrong answers, so keep it free of escapes.
 */
const RECORD_SNIPPET = `from deepgym import Action, DeepGym, MultiTurnEnvironment
from deepgym.console import record_episode
from deepgym.traces import AgentMeta

LOG = '''r1 GET /orders 200
r2 POST /orders 503
r3 GET /favicon.ico 404
r4 GET /reports 500
'''

env = MultiTurnEnvironment(
    name='failed_requests',
    task='Write the ids of the failed requests (status 500 or above) '
    'in access.log to failed.txt, one per line, then send done.',
    files={'access.log': LOG},
    final_verifier_code='''
import json, pathlib
out = pathlib.Path('failed.txt')
ok = out.is_file() and sorted(out.read_text().split()) == ['r2', 'r4']
print(json.dumps({'score': float(ok), 'passed': ok}))
''',
)
script = iter([
    Action(action_type='bash', content='cat access.log'),
    Action(
        action_type='bash',
        content="awk '$4 >= 500 {print $1}' access.log > failed.txt",
    ),
    Action(action_type='done'),
])

# Your agent goes here: an observation in, the next action out.
def agent(observation):
    return next(script)

# mode='local' runs the actions on this machine with no sandbox.
# For an agent you do not trust, use a sandbox: mode='docker'.
dg = DeepGym(mode='local')
with dg.trace(env, AgentMeta(name='scripted')) as tr:
    observation = tr.start()
    while not tr.done:
        observation = tr.step(agent(observation)).observation
    tr.score()
record_episode(tr.trace)`;

/**
 * The name has the room the numbers leave. Beside a replay or on a phone the list keeps the name,
 * the score and the verdict; the steps and the date come back with room.
 */
const columns: ColumnDef<EpisodeSummary>[] = [
  {
    id: 'environment',
    accessorKey: 'environment',
    header: 'Environment',
    cell: ({ row }) => <NameLine text={row.original.environment || 'unnamed'} className="block" />,
    meta: { className: `${NAME_CELL} font-mono text-text-primary` },
  },
  {
    id: 'steps',
    accessorKey: 'steps',
    header: 'Steps',
    meta: { align: 'end', className: 'min-w-24 tabular-nums', hideBelow: '40rem' },
  },
  {
    id: 'score',
    accessorKey: 'score',
    header: 'Score',
    cell: ({ row }) => formatScore(row.original.score),
    meta: { align: 'end', className: 'min-w-20 tabular-nums @min-[40rem]:min-w-24' },
  },
  {
    id: 'verdict',
    header: 'Verdict',
    cell: ({ row }) => <VerdictBadge verdict={row.original} />,
    // A name here is long: a title, or an id that begins with the name of its pack. So a row keeps
    // more beside a reason than in other tables (`VerdictBadge`). Narrower than 40rem it keeps
    // 18rem: a name of 11.25rem, the score (5rem) and this cell's insets (1.75rem). From 40rem it
    // keeps 31rem: a name of 10.5rem, the steps, the score and the date (6, 6 and 7rem) and the
    // insets (1.5rem).
    meta: {
      className: cx(
        'whitespace-nowrap @min-[40rem]:min-w-28',
        '@max-[40rem]/table:[--verdict-rest:18rem] @min-[40rem]/table:[--verdict-rest:31rem]',
      ),
    },
  },
  {
    id: 'recorded',
    accessorKey: 'created_at',
    header: 'Recorded',
    cell: ({ row }) => timeAgo(row.original.created_at),
    meta: {
      align: 'end',
      className: 'min-w-28 whitespace-nowrap text-text-secondary',
      hideBelow: '40rem',
    },
  },
];

/** What the script leaves on this page, for a reader who has not seen a replay yet. */
const REPLAY_HOLDS = [
  'Each step: what the agent saw and what it did next.',
  'The screen at each step, on a desktop environment.',
  'A reward on a step, only where a step verifier graded it.',
  'The final score and the verdict.',
];

/** A new install: the script that records a first episode, how to run it and what it leaves here. */
function FirstEpisode() {
  return (
    <div className="@container">
      <Card>
        <EmptyState title="No episodes recorded yet">
          Run this script to record one, then put your own environment and agent in its place.
        </EmptyState>
        <div className="grid items-start gap-4 @min-[56rem]:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
          <CodeBlock code={RECORD_SNIPPET} filename="record.py" language="python" showLineNumbers wrap />
          <div className="flex min-w-0 flex-col gap-4">
            <section className="flex flex-col gap-1.5">
              <h2 className="text-section-title text-text-primary">Run it</h2>
              <CommandLine text="python record.py" />
              <p className="text-body-2-regular text-text-secondary">
                The episode shows up on this page within 10 seconds, and under Traces.
              </p>
            </section>
            <section className="flex flex-col gap-1.5">
              <h2 className="text-section-title text-text-primary">What the replay holds</h2>
              <ul className="divide-y divide-separator-border text-body-2-regular text-text-secondary">
                {REPLAY_HOLDS.map((line) => (
                  <li key={line} className="py-1.5">
                    {line}
                  </li>
                ))}
              </ul>
            </section>
          </div>
        </div>
      </Card>
    </div>
  );
}

/**
 * Recorded episodes, a server page at a time, filtered by environment and verdict (?environment=,
 * ?verdict=), and the replay of the one that is open (?id=). A desktop opens on the newest episode,
 * since a list alone leaves most of the page empty; a phone opens on the list.
 *
 * The replay has the page, and the first crumb leads back to the list. Only where the page is wide
 * enough for the replay's screen and steps beside a list does the list stay, as a rail with the
 * open episode marked.
 */
export function EpisodesPage() {
  const [environment, setEnvironment] = useQueryParam('environment');
  const [verdict, setVerdict] = useQueryParam('verdict');
  const [selected, setSelected] = useQueryParam('id');
  const filters = new URLSearchParams();
  if (environment) filters.set('environment', environment);
  if (verdict) filters.set('verdict', verdict);
  const { data, error, paging } = usePagedApi<EpisodePage>('/episodes', 10_000, filters.toString());
  const filtered = filters.size > 0;

  // The newest episode opens by itself once: the first one there is, so also the first recorded
  // while the page is open. A phone and a filtered list stay a list. Once the URL names an episode
  // the URL decides, so the way back to the list stays on the list. It opens in the page's own
  // history entry, while an episode picked in the list gets a new one: Back leads to the list.
  const phone = usePhone();
  const [opening, setOpening] = useState(true);
  const newest = opening && !filtered && !phone ? data?.episodes[0]?.id : undefined;
  const shown = selected ?? newest ?? null;
  useEffect(() => {
    if (!opening) return;
    if (selected || filtered || phone) setOpening(false);
    else if (newest) setSelected(newest);
  }, [opening, selected, filtered, phone, newest, setSelected]);

  const episode = useApi<EpisodeDetail>(shown ? `/episodes/${shown}` : null);
  // The list has the name before the episode itself has loaded.
  const open = episode.data ?? data?.episodes.find((row) => row.id === shown);

  return (
    <>
      {shown ? (
        <PageHeader
          breadcrumb={[
            { label: 'Episodes', href: `/episodes/${filtered ? `?${filters}` : ''}` },
            { label: <span className="font-mono">{shown}</span> },
          ]}
          title={open ? open.environment || 'unnamed' : 'Episode'}
          description={open && `${plural(open.steps, 'step')}, recorded ${timeAgo(open.created_at)}`}
        />
      ) : (
        <PageHeader
          title="Episodes"
          description="Recorded multi-turn and computer-use trajectories, replayed step by step."
        />
      )}
      {data?.total === 0 && !filtered && !shown ? (
        <FirstEpisode />
      ) : (
        // By the room the page has, not by the window: the replay lays its screen beside its steps
        // from 52rem, and keeps that beside a 22rem list.
        <div className="@container">
          <div
            className={cx('grid items-start gap-3', shown && '@min-[88rem]:grid-cols-[22rem_minmax(0,1fr)]')}
          >
            {/* The wrapper is what hides: the card sets its own display, which a class on it cannot change. */}
            <div className={cx('@container min-w-0', shown && '@max-[88rem]:hidden')}>
              <Card title="Recorded" flush>
                <div className="flex flex-wrap items-center gap-2 px-4 pb-3">
                  <FilterSelect
                    label="environments"
                    value={environment}
                    options={data?.environments ?? []}
                    onChange={setEnvironment}
                  />
                  <FilterSelect
                    label="verdicts"
                    value={verdict}
                    options={[...EPISODE_VERDICTS]}
                    onChange={setVerdict}
                  />
                  <span className="ms-auto text-caption-1-regular text-text-tertiary tabular-nums">
                    {plural(data?.total ?? 0, 'episode')}
                  </span>
                </div>
                <DataTable
                  label="Episodes"
                  data={data?.episodes ?? []}
                  columns={columns}
                  onRowAction={(row) => setSelected(row.id, 'push')}
                  currentId={shown ?? undefined}
                  serverPaging={paging}
                  empty={
                    error ? (
                      <TableLoadError what="episodes" error={error} />
                    ) : data ? (
                      <EmptyState title="No episodes match">Clear a filter to see more episodes.</EmptyState>
                    ) : (
                      <Loading label="Loading episodes" />
                    )
                  }
                />
              </Card>
            </div>
            {shown && (
              <div className="min-w-0">
                {episode.error ? (
                  <EmptyState title="Could not load episode">{episode.error}</EmptyState>
                ) : episode.data ? (
                  <EpisodeReplay key={shown} episode={episode.data} />
                ) : (
                  <Loading label={`Loading episode ${shown}`} />
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </>
  );
}
