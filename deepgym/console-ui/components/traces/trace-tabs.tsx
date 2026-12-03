'use client';

import { SegmentedControl } from '@/components/affect/segmented-control-clean';
import { fileHistory, screenFrames } from '@/lib/trace';
import type { Trace, TraceDetail } from '@/lib/types';
import type { Stepper } from '@/lib/use-stepper';
import { cx } from '@/utils/cx';
import { FilesTab } from './files-tab';
import { GradeTab } from './grade-tab';
import { InfoTab } from './info-tab';
import { LogsTab } from './logs-tab';
import { ScreenTab } from './screen-tab';
import { StepTab } from './step-tab';

const TABS = [
  { value: 'screen', label: 'Screen' },
  { value: 'step', label: 'Step' },
  { value: 'files', label: 'Files' },
  { value: 'grade', label: 'Grade' },
  { value: 'logs', label: 'Logs' },
  { value: 'info', label: 'Info' },
] as const;

/** The most tabs a trace page shows: a longer row is a list to read, not a choice to make. */
const MOST_TABS = 5;

type TraceTab = (typeof TABS)[number]['value'];

interface TraceTabOption {
  value: TraceTab;
  label: string;
  count?: number;
}

/**
 * The tabs a trace has, in order: Screen only with screenshots (and then first, so a desktop
 * trace opens on its screen), Files only when the agent wrote some. A trace with both would have
 * one tab too many, so its logs go to the end of Info and Logs is left out.
 */
export function traceTabs(trace: Trace): TraceTabOption[] {
  const files = fileHistory(trace.steps).length;
  const screens = screenFrames(trace).length > 0;
  const tabs = TABS.filter(
    ({ value }) => (value !== 'screen' || screens) && (value !== 'files' || files > 0),
  ).map((tab) => (tab.value === 'files' ? { ...tab, count: files } : tab));
  return tabs.length > MOST_TABS ? tabs.filter(({ value }) => value !== 'logs') : tabs;
}

interface TraceTabBarProps {
  tabs: TraceTabOption[];
  selected: TraceTab;
  onChange: (tab: TraceTab) => void;
  /** The id of the panel the tabs switch. */
  panelId: string;
}

/** The page's tab row, for the top bar: which part of the trace the inspector shows. */
export function TraceTabBar({ tabs, selected, onChange, panelId }: TraceTabBarProps) {
  return (
    <SegmentedControl
      variant="underline"
      kind="tabs"
      aria-label="Trace details"
      options={tabs.map((tab) => ({ ...tab, controls: panelId }))}
      value={selected}
      onChange={onChange}
    />
  );
}

interface TraceTabPanelProps {
  detail: TraceDetail;
  stepper: Stepper;
  /** The page's tabs, as `traceTabs` gave them. */
  tabs: TraceTabOption[];
  /** The open one. */
  tab: TraceTab;
  id: string;
  /** Height classes from the page: the panel scrolls inside whatever height they leave it. */
  className?: string;
}

/**
 * The inspector beside the step list: the open tab, for the selected step and the whole trace.
 * The page gives it its surface, a pane or a card.
 */
export function TraceTabPanel({ detail, stepper, tabs, tab, id, className }: TraceTabPanelProps) {
  const { trace } = detail;
  return (
    <div
      role="tabpanel"
      id={id}
      aria-label={TABS.find((item) => item.value === tab)?.label}
      className={cx('scrollbar-thin overflow-y-auto p-4', className)}
    >
      {tab === 'screen' && <ScreenTab detail={detail} stepper={stepper} />}
      {tab === 'step' && <StepTab detail={detail} selected={stepper.index} />}
      {tab === 'files' && <FilesTab steps={trace.steps} selected={stepper.index} onSelect={stepper.select} />}
      {tab === 'grade' && <GradeTab detail={detail} onSelect={stepper.select} />}
      {tab === 'logs' && <LogsTab trace={trace} />}
      {tab === 'info' && (
        <InfoTab
          detail={detail}
          selected={stepper.index}
          onSelect={stepper.select}
          withLogs={!tabs.some(({ value }) => value === 'logs')}
        />
      )}
    </div>
  );
}
