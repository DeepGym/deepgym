'use client';

import { useId, useTransition } from 'react';
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from '@/components/affect/resizable-clean';
import { Card } from '@/components/ui/card';
import { LoadError, NotLoaded } from '@/components/ui/not-loaded';
import { Notice } from '@/components/ui/notice';
import { useApi } from '@/lib/api';
import type { TraceDetail } from '@/lib/types';
import { useMediaQuery } from '@/lib/use-media-query';
import { oneOf, useQueryParam, useUrlTab } from '@/lib/use-query-param';
import { STEPS_VIEWS, StepList, type StepsView } from './step-list';
import { TRACES_CRUMB, TraceHeader } from './trace-header';
import { TraceTabBar, TraceTabPanel, traceTabs } from './trace-tabs';
import { useStepInUrl } from './use-step-in-url';
import { useTabInView } from './use-tab-in-view';

/** How often a trace is asked for again while it loads or has no end event. */
const POLL_MS = 3000;

/** From this width the step list and the inspector fit side by side. */
const WIDE = '(min-width: 80rem)';

/**
 * On a wide window the page is at least as tall as the room the app shell leaves it: the window,
 * less the panel's margin and hairlines (14px) and its padding (2rem). The split takes what the
 * top bar, the task and the stats leave of that room, however tall they are, so a long trace
 * scrolls inside its pane and never scrolls the page.
 */
const FILL = 'flex min-h-[calc(100dvh-2.875rem)] flex-col';

/** A loaded trace: its header, then the step list and the open tab, side by side where they fit. */
function TraceView({ detail, refreshError }: { detail: TraceDetail; refreshError?: string }) {
  const { trace } = detail;
  // A tab or a kind goes to the URL through the router, which asks the server for the route
  // first. A history write that lands before the answer makes the router drop the change, and
  // the click with it, so the step waits its turn while the router is navigating.
  const [navigating, navigate] = useTransition();
  // A CLI run's steps are its turns.
  const stepper = useStepInUrl(detail.cli_turns?.length ?? trace.steps.length, navigating);
  const tabs = traceTabs(trace);
  const [{ value: tab }, writeTab] = useUrlTab('tab', tabs);
  const setTab = (value: string) => navigate(() => writeTab(value));
  const inView = useTabInView(navigate);
  // The kind of step picked out is a filter, so it is in the URL like the tab and the step.
  const [kind, writeKind] = useQueryParam('kind');
  const setKind = (value: string | null) => navigate(() => writeKind(value));
  // So is the layout of the steps: a link to the grid of screens opens the grid.
  const [view, writeView] = useQueryParam('view');
  const setView = (value: StepsView) => navigate(() => writeView(value === STEPS_VIEWS[0] ? null : value));
  const panelId = useId();
  // The page is built stacked, then checked: nothing knows the window's width before the browser.
  const wide = useMediaQuery(WIDE);
  const list = {
    detail,
    stepper,
    onShowGrade: () => {
      setTab('grade');
      inView.show();
    },
    kind,
    onKindChange: setKind,
    view: oneOf(STEPS_VIEWS, view),
    onViewChange: setView,
    // Side by side on the Step tab, what came back from the selected step is the inspector's to show,
    // once. On any other tab, such as a desktop trace's Screen, it stays under the step's row.
    stepBeside: wide && tab === 'step',
  };
  const panel = { detail, stepper, tabs, tab, id: panelId };
  return (
    <div className={wide ? FILL : undefined}>
      <TraceHeader
        detail={detail}
        tabs={
          // biome-ignore lint/a11y/noStaticElementInteractions: not a control itself, it hears the clicks on the tabs.
          // biome-ignore lint/a11y/useKeyWithClickEvents: Enter on a tab is a click too.
          <div ref={inView.row} className="contents" onClick={inView.show}>
            <TraceTabBar tabs={tabs} selected={tab} onChange={setTab} panelId={panelId} />
          </div>
        }
      />
      <LoadError what="this trace" error={refreshError} stale className="mt-3" />
      {detail.unreadable.length > 0 && (
        <Notice tone="warning" className="mt-3">
          A stored copy of this trace could not be read (in {detail.unreadable.join(', ')}). This page shows
          the copies that could.
        </Notice>
      )}
      {/* The gaps under here are wrappers' margins: a card takes no margin of its own. */}
      {wide ? (
        // One card, split by a line the reader can drag, in the room the page has left. A desktop
        // trace starts with the wider side on the screen.
        <div className="relative mt-3 min-h-[22rem] flex-1">
          {/* A size container: the card is sized to this room, and so is the screen's frame. */}
          <div className="absolute inset-0 [container-type:size]">
            <Card flush>
              <div className="h-[100cqh]">
                <ResizablePanelGroup>
                  <ResizablePanel defaultSize={tabs[0].value === 'screen' ? 40 : 50} minSize={25}>
                    <StepList {...list} className="h-full" />
                  </ResizablePanel>
                  <ResizableHandle aria-label="Resize the step list and the inspector" />
                  <ResizablePanel minSize={30}>
                    <TraceTabPanel {...panel} className="h-full" />
                  </ResizablePanel>
                </ResizablePanelGroup>
              </div>
            </Card>
          </div>
        </div>
      ) : (
        // Stacked: the inspector goes under the step list, on the same page. The list keeps to
        // most of a screen so the inspector stays in reach, and a click on a tab scrolls to it.
        <div className="mt-3 flex flex-col gap-3">
          <Card flush>
            <StepList {...list} className="max-h-[70dvh]" />
          </Card>
          {/* Around the card, not in it: the card clips, and a scroll margin inside it would not count. */}
          <div ref={inView.content}>
            <Card flush>
              <TraceTabPanel {...panel} />
            </Card>
          </div>
        </div>
      )}
    </div>
  );
}

/**
 * One trace (?id=) as a page: its top bar, the step list (?step=, as a list or as a grid of
 * screens, ?view=), and the inspector tab the URL names (?tab=). Polls until the episode ends.
 */
export function TraceInspector() {
  const [id] = useQueryParam('id');
  const { data, error, notFound } = useApi<TraceDetail>(
    // Screenshots as URLs, fetched a frame at a time, not inline in the answer.
    id ? `/traces/${encodeURIComponent(id)}?screenshots=url` : null,
    POLL_MS,
    (trace) => trace.finished_at === null,
  );

  // A trace the API has since left out (it ended with no verdict) reads not found, not a stale page.
  if (!data || notFound) {
    return <NotLoaded title="Trace" list={TRACES_CRUMB} id={id} error={error} notFound={notFound} />;
  }
  return <TraceView key={id} detail={data} refreshError={error} />;
}
