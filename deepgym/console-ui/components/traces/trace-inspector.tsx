'use client';

import { RiRouteLine } from '@remixicon/react';
import { ButtonLink } from '@/components/base/buttons/button';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { Notice } from '@/components/ui/notice';
import { useApi } from '@/lib/api';
import type { TraceDetail } from '@/lib/types';
import { useQueryParam } from '@/lib/use-query-param';
import { useStepper } from '@/lib/use-stepper';
import { TraceHeader } from './trace-header';
import { TraceTabs } from './trace-tabs';
import { TraceTimeline } from './trace-timeline';
import { Transcript } from './transcript';

/**
 * On large screens the transcript and the tab panels are at most the window between the header and
 * the timeline, and scroll on their own past that; shorter content keeps its own height. The panels
 * sit under the tab strip, so they are 3rem shorter.
 */
const PANE_HEIGHT = 'lg:max-h-[max(24rem,calc(100dvh-25rem))]';
const PANEL_HEIGHT = 'lg:max-h-[max(21rem,calc(100dvh-28rem))]';

function TraceView({ detail, refreshError }: { detail: TraceDetail; refreshError?: string }) {
  const stepper = useStepper(detail.trace.steps.length);
  return (
    <>
      <TraceHeader detail={detail} />
      {refreshError && (
        <Notice tone="error" className="mt-3">
          Could not refresh this trace: {refreshError}
        </Notice>
      )}
      {/* Side by side only from xl: below that each column would be too narrow for a step card. */}
      <div className="mt-4 grid grid-cols-1 items-start gap-4 xl:grid-cols-[minmax(0,7fr)_minmax(0,5fr)]">
        <Transcript
          detail={detail}
          selected={stepper.index}
          onSelect={stepper.select}
          className={PANE_HEIGHT}
        />
        <TraceTabs
          detail={detail}
          selected={stepper.index}
          onSelect={stepper.select}
          panelClassName={PANEL_HEIGHT}
        />
      </div>
      {detail.trace.steps.length > 0 && <TraceTimeline steps={detail.trace.steps} stepper={stepper} />}
    </>
  );
}

/** One trace (?id=): its transcript, screens, files, logs, grade and provenance. Polls until the episode ends. */
export function TraceInspector() {
  const [id] = useQueryParam('id');
  const { data, error } = useApi<TraceDetail>(
    id ? `/trace-files/${encodeURIComponent(id)}` : null,
    3000,
    (trace) => trace.finished_at === null,
  );

  if (!id || (error && !data)) {
    return (
      <EmptyState icon={RiRouteLine} title={id ? 'Could not load this trace' : 'No trace selected'}>
        {error && <p className="mb-3">{error}</p>}
        <ButtonLink size="small" variant="secondary" href="/traces/">
          Back to traces
        </ButtonLink>
      </EmptyState>
    );
  }
  if (!data) return <Loading label={`Loading trace ${id}`} />;
  return <TraceView key={id} detail={data} refreshError={error} />;
}
