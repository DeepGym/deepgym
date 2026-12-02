'use client';

import { useMemo } from 'react';
import { Tab, TabPanel, Tabs } from '@/components/base/tabs/tabs';
import { Card } from '@/components/ui/card';
import { TabStrip } from '@/components/ui/tab-strip';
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

interface TraceTabsProps {
  detail: TraceDetail;
  /** 0-based position of the selected step. */
  selected: number;
  onSelect: (index: number) => void;
  /** Height classes for the scrolling panels. */
  panelClassName?: string;
}

/** Screen (only when the trace has screenshots), Files, Logs, Timing, Grade, QA and Info for the selected step and trace. */
export function TraceTabs({ detail, selected, onSelect, panelClassName }: TraceTabsProps) {
  const { trace } = detail;
  const hasScreens = useMemo(() => screenFrames(trace).length > 0, [trace]);
  const files = useMemo(() => fileHistory(trace.steps).length, [trace.steps]);
  const panel = cx('scrollbar-thin overflow-y-auto p-4', panelClassName);
  return (
    <Card flush>
      <Tabs defaultSelectedKey={hasScreens ? 'screen' : 'grade'} className="gap-0">
        <TabStrip aria-label="Trace details" className="px-3">
          {hasScreens && <Tab id="screen">Screen</Tab>}
          <Tab id="files" count={files}>
            Files
          </Tab>
          <Tab id="logs">Logs</Tab>
          <Tab id="timing">Timing</Tab>
          <Tab id="grade">Grade</Tab>
          <Tab id="qa">QA</Tab>
          <Tab id="info">Info</Tab>
        </TabStrip>
        {hasScreens && (
          <TabPanel id="screen" className={panel}>
            <ScreenTab trace={trace} selected={selected} onSelect={onSelect} />
          </TabPanel>
        )}
        <TabPanel id="files" className={panel}>
          <FilesTab steps={trace.steps} selected={selected} onSelect={onSelect} />
        </TabPanel>
        <TabPanel id="logs" className={panel}>
          <LogsTab trace={trace} />
        </TabPanel>
        <TabPanel id="timing" className={panel}>
          <TimingTab trace={trace} selected={selected} onSelect={onSelect} />
        </TabPanel>
        <TabPanel id="grade" className={panel}>
          <GradeTab detail={detail} />
        </TabPanel>
        <TabPanel id="qa" className={panel}>
          <QAPanel
            traceId={detail.id}
            onSelectStep={(step) => onSelect(trace.steps.findIndex((item) => item.index === step))}
          />
        </TabPanel>
        <TabPanel id="info" className={panel}>
          <InfoTab detail={detail} />
        </TabPanel>
      </Tabs>
    </Card>
  );
}
