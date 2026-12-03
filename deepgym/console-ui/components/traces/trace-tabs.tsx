'use client';

import { useId, useMemo, useState } from 'react';
import { SegmentedControl } from '@/components/affect/segmented-control-clean';
import { Card } from '@/components/ui/card';
import { fileHistory, screenFrames } from '@/lib/trace';
import type { TraceDetail } from '@/lib/types';
import { cx } from '@/utils/cx';
import { FilesTab } from './files-tab';
import { GradeTab } from './grade-tab';
import { InfoTab } from './info-tab';
import { LogsTab } from './logs-tab';
import { QAPanel } from './qa-panel';
import { ScreenTab } from './screen-tab';
import { TimingTab } from './timing-tab';

type TabId = 'screen' | 'files' | 'logs' | 'timing' | 'grade' | 'qa' | 'info';

interface TraceTabsProps {
  detail: TraceDetail;
  /** 0-based position of the selected step. */
  selected: number;
  onSelect: (index: number) => void;
  /** Height classes for the scrolling panel. */
  panelClassName?: string;
}

/** Screen (only when the trace has screenshots), Files, Logs, Timing, Grade, Trace audit and Info for the selected step and trace. */
export function TraceTabs({ detail, selected, onSelect, panelClassName }: TraceTabsProps) {
  const { trace } = detail;
  const hasScreens = useMemo(() => screenFrames(trace).length > 0, [trace]);
  const files = useMemo(() => fileHistory(trace.steps).length, [trace.steps]);
  const [tab, setTab] = useState<TabId>(hasScreens ? 'screen' : 'grade');
  const panelId = useId();
  const tabs: { value: TabId; label: string; count?: number }[] = [
    ...(hasScreens ? [{ value: 'screen' as const, label: 'Screen' }] : []),
    { value: 'files', label: 'Files', count: files },
    { value: 'logs', label: 'Logs' },
    { value: 'timing', label: 'Timing' },
    { value: 'grade', label: 'Grade' },
    // Not "QA": that is the gate an environment passes, and this checks one trace.
    { value: 'qa', label: 'Trace audit' },
    { value: 'info', label: 'Info' },
  ];
  return (
    <Card flush>
      <div className="px-4">
        <SegmentedControl
          variant="underline"
          kind="tabs"
          className="w-full"
          aria-label="Trace details"
          options={tabs.map((option) => ({ ...option, controls: panelId }))}
          value={tab}
          onChange={setTab}
        />
      </div>
      <div
        role="tabpanel"
        id={panelId}
        aria-label={tabs.find((option) => option.value === tab)?.label}
        className={cx('scrollbar-thin overflow-y-auto p-4', panelClassName)}
      >
        {tab === 'screen' && <ScreenTab trace={trace} selected={selected} onSelect={onSelect} />}
        {tab === 'files' && <FilesTab steps={trace.steps} selected={selected} onSelect={onSelect} />}
        {tab === 'logs' && <LogsTab trace={trace} />}
        {tab === 'timing' && <TimingTab trace={trace} selected={selected} onSelect={onSelect} />}
        {tab === 'grade' && <GradeTab detail={detail} />}
        {tab === 'qa' && (
          <QAPanel
            traceId={detail.id}
            onSelectStep={(step) => onSelect(trace.steps.findIndex((item) => item.index === step))}
          />
        )}
        {tab === 'info' && <InfoTab detail={detail} />}
      </div>
    </Card>
  );
}
