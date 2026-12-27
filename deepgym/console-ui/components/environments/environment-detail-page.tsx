'use client';

import { useRouter } from 'next/navigation';
import { useId } from 'react';
import { Button } from '@/components/affect/button-clean';
import { SegmentedControl } from '@/components/affect/segmented-control-clean';
import { NotLoaded } from '@/components/ui/not-loaded';
import { PageHeader } from '@/components/ui/page-header';
import { envPath, useApi } from '@/lib/api';
import { plural } from '@/lib/format';
import type { EnvironmentDetail, EnvironmentSummary, QAReport } from '@/lib/types';
import { useQueryParam, useUrlTab } from '@/lib/use-query-param';
import { difficultyFact } from './difficulty';
import { idsByName, latestReports, sampleTrace } from './evidence';
import { FilesTab } from './files-tab';
import { OverviewTab } from './overview-tab';
import { QATab } from './qa-tab';
import { RunsTab } from './runs-tab';
import { TasksTab } from './tasks-tab';
import { useAttempts } from './use-attempts';

/** The page's tabs, in order; the first is the one shown when the URL names none. */
const TABS = [
  { value: 'overview', label: 'Overview' },
  { value: 'tasks', label: 'Tasks' },
  { value: 'runs', label: 'Runs' },
  { value: 'qa', label: 'QA gate' },
  { value: 'files', label: 'Files' },
] as const;

/** The page that lists the environments: the breadcrumb, and where a page with none to show leads. */
const LIST = { label: 'Environments', href: '/environments/' };

/**
 * The id a link means by `asked`, or null until the registry says: a trace, a run or an older link
 * may name an environment by its folder alone, while its QA report and attempts are filed under
 * the id the registry lists. A name the registry does not know, or a registry that failed to load,
 * leaves the id as written: the server loads a gym outside the registry by its folder.
 */
function resolveId(
  asked: string | null,
  envs: EnvironmentSummary[] | undefined,
  listError: string | undefined,
): string | null {
  if (!asked) return null;
  if (envs) return idsByName(envs.map((env) => env.id)).get(asked) ?? asked;
  return listError ? asked : null;
}

/** One environment (?id=) as its own page, a tab (?tab=) at a time; the facts are on the overview tab. */
export function EnvironmentDetailPage() {
  const router = useRouter();
  const [asked] = useQueryParam('id');
  const [tab, setTab] = useUrlTab('tab', TABS);
  const panelId = useId();
  const { data: envs, error: listError } = useApi<EnvironmentSummary[]>(asked ? '/environments' : null);
  const id = resolveId(asked, envs, listError);
  const {
    data: env,
    error,
    notFound,
  } = useApi<EnvironmentDetail>(id ? `/environments/${envPath(id)}` : null);
  // Every report: one may name the environment by its folder, which the server's filter would miss.
  // The lists leave out a library gym you never ran, so its report is asked for by its name.
  const unlisted = envs?.every((item) => item.id !== id);
  const qa = useApi<QAReport[]>(id && (unlisted ? `/qa?environment=${encodeURIComponent(id)}` : '/qa'));
  const attempted = useAttempts(envs, id);
  // Without the registry list the attempts never resolve, so its error is theirs too.
  const { attempts, unreadable } = attempted;
  const attemptsError = listError ?? attempted.error;

  if (!env || notFound) {
    return <NotLoaded title="Environment" list={LIST} id={asked} error={error} notFound={notFound} />;
  }

  const mine = attempts?.get(env.id);
  const ids = envs?.map((item) => item.id) ?? [];
  const report = qa.data && (latestReports(qa.data, ids).get(env.id) ?? null);
  const counts: Partial<Record<typeof tab.value, number>> = { tasks: env.variants, runs: mine?.length };
  const facts = [
    env.kind,
    plural(env.variants, 'task'),
    difficultyFact(env.difficulty),
    env.domain,
    env.family !== env.kind ? env.family : '',
  ]
    .filter(Boolean)
    .join(' · ');
  const go = (path: string) => router.push(`${path}${encodeURIComponent(env.id)}`);

  return (
    <>
      <PageHeader
        title={env.name}
        breadcrumb={[LIST]}
        // The id and facts give way first on a narrow bar, so the title and action keep one line.
        description={
          <>
            <span className="font-mono">{env.id}</span> · {facts}
          </>
        }
        actions={
          env.kind === 'single-turn' ? (
            <Button size="sm" onClick={() => go('/runs/?new=')}>
              New run
            </Button>
          ) : (
            <Button size="sm" variant="secondary" onClick={() => go('/episodes/?environment=')}>
              Episodes
            </Button>
          )
        }
        tabs={
          <SegmentedControl
            aria-label="Environment"
            variant="underline"
            kind="tabs"
            size="sm"
            options={TABS.map((option) => ({ ...option, count: counts[option.value], controls: panelId }))}
            value={tab.value}
            onChange={setTab}
          />
        }
      />
      <div role="tabpanel" id={panelId} aria-label={tab.label} className="min-w-0">
        {tab.value === 'overview' && (
          <OverviewTab
            env={env}
            sample={mine ? (sampleTrace(mine) ?? null) : undefined}
            error={attemptsError}
            report={report}
            reportError={qa.error}
          />
        )}
        {tab.value === 'tasks' && <TasksTab env={env} />}
        {tab.value === 'runs' && (
          <RunsTab
            id={env.id}
            attempts={mine}
            error={attemptsError}
            unreadable={unreadable}
            stepLimit={env.max_steps}
          />
        )}
        {tab.value === 'qa' && <QATab env={env} report={report} error={qa.error} />}
        {tab.value === 'files' && <FilesTab env={env} />}
      </div>
    </>
  );
}
