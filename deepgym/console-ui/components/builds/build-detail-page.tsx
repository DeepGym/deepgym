'use client';

import { useId } from 'react';
import { SegmentedControl, type SegmentOption } from '@/components/affect/segmented-control-clean';
import { LoadError, NotLoaded } from '@/components/ui/not-loaded';
import { Notice } from '@/components/ui/notice';
import { PageHeader } from '@/components/ui/page-header';
import { TextLink } from '@/components/ui/text-link';
import { useApi } from '@/lib/api';
import { useQueryParam } from '@/lib/use-query-param';
import { agentLabel, buildTitle, isBuilding, REFRESH_MS, reviewNotes } from './build';
import { BuildFacts } from './build-facts';
import { BuildFiles } from './build-files';
import { BuildStatusBadge } from './build-status-badge';
import { BuildTranscript } from './build-transcript';
import { GateCard } from './gate-card';
import { GoOn } from './go-on';
import { RunAgain } from './run-again';
import { ShortId } from './short-id';
import type { BuildDetail } from './types';

const BUILDS = { label: 'Builds', href: '/builds/' };

type View = 'session' | 'files';

/**
 * One build: its status and actions in the bar, the authoring Session and the gym's Files as tabs
 * (?tab=), beside the QA gate card and the build's details. Asks for news until the build has ended.
 */
export function BuildDetailPage() {
  const [id] = useQueryParam('id');
  const [tab, setTab] = useQueryParam('tab');
  const panelId = useId();
  const path = id ? `/builds/${encodeURIComponent(id)}` : null;
  const { data: build, error, notFound } = useApi<BuildDetail>(path, REFRESH_MS, isBuilding);

  if (!build || notFound) {
    return <NotLoaded title="Build" list={BUILDS} id={id} error={error} notFound={notFound} />;
  }

  // A build that ran in the builder's own terminal has no session to read, so its files open first.
  const first: View = build.session || build.headless ? 'session' : 'files';
  const view: View = tab === 'files' || tab === 'session' ? tab : first;
  const review = reviewNotes(build.gate);
  const views: SegmentOption<View>[] = [
    { value: 'session', label: 'Session', controls: panelId },
    { value: 'files', label: 'Files', count: build.files.length, controls: panelId },
  ];
  return (
    <>
      <PageHeader
        breadcrumb={[BUILDS, { label: <ShortId value={build.id} /> }]}
        title={buildTitle(build)}
        description={`${agentLabel(build.agent)} from ${build.source}`}
        actions={
          <>
            {/* A status region, so a screen reader hears the build end without the page being read again. */}
            <span role="status">
              <BuildStatusBadge status={build.status} />
            </span>
            {!isBuilding(build) && <RunAgain build={build} />}
            {build.environment && (
              <TextLink href={`/environments/?env=${encodeURIComponent(build.environment)}`}>
                Open gym
              </TextLink>
            )}
          </>
        }
        tabs={
          <SegmentedControl
            variant="underline"
            kind="tabs"
            aria-label="Build views"
            options={views}
            value={view}
            onChange={(next) => setTab(next === first ? null : next)}
          />
        }
      />
      <LoadError what="this build" error={error} stale className="mb-3" />
      {/* Red only for a failed gate: a crash or a gate that never ran left no verdict. */}
      {build.error && (
        <Notice tone={build.status === 'gate_failed' ? 'error' : 'neutral'} className="mb-3">
          {build.error}
        </Notice>
      )}
      {/* Up here, since the three gate rows on the gate card all read pass on such a build. */}
      {review.length > 0 && (
        <Notice tone="warning" className="mb-3">
          {review.map((line, index) => (
            <span key={index} className="block">
              {line}
            </span>
          ))}
        </Notice>
      )}
      <GoOn build={build} />
      {/* From xl: the open tab on the left, the gate and the details in a right column.
          Narrower: one column in the same order, so the tab row sits right above its panel. */}
      <div className="grid gap-3 xl:grid-cols-[minmax(0,1fr)_24rem] xl:grid-rows-[auto_1fr] xl:items-start">
        <div
          role="tabpanel"
          id={panelId}
          aria-label={view === 'files' ? 'Files' : 'Session'}
          className="min-w-0 xl:col-start-1 xl:row-span-2 xl:row-start-1"
        >
          {view === 'files' ? <BuildFiles build={build} /> : <BuildTranscript build={build} />}
        </div>
        <div className="min-w-0 xl:col-start-2 xl:row-start-1">
          <GateCard build={build} />
        </div>
        <div className="min-w-0 xl:col-start-2 xl:row-start-2">
          <BuildFacts build={build} />
        </div>
      </div>
    </>
  );
}
