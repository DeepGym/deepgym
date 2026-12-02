'use client';

import { RiRouteLine } from '@remixicon/react';
import { type ReactNode, useEffect, useRef } from 'react';
import { ToolCallGroup } from '@/components/affect/tool-call-card';
import { Card } from '@/components/ui/card';
import { EmptyState } from '@/components/ui/empty-state';
import { Notice } from '@/components/ui/notice';
import { scrollToShow } from '@/lib/timeline';
import type { TraceDetail, TraceStep } from '@/lib/types';
import { cx } from '@/utils/cx';
import { ExpandableText } from './expandable-text';
import { StepCall, stepCardProps } from './step-call';
import { TranscriptMessage } from './transcript-message';

function Block({ title, children }: { title: string; children: ReactNode }) {
  return (
    <Card>
      <h3 className="mb-1.5 text-section-label text-text-tertiary">{title}</h3>
      {children}
    </Card>
  );
}

interface TurnProps {
  steps: TraceStep[];
  /** 0-based position of the selected step. */
  selected: number;
  onSelect: (index: number) => void;
}

/** One model turn: the messages new at its first step, then the actions its reply took. */
function Turn({ steps, selected, onSelect }: TurnProps) {
  const calls = steps.map((step) => (
    <StepCall
      key={step.index}
      {...stepCardProps(step)}
      step={step}
      selected={step.index === selected + 1}
      onSelect={onSelect}
    />
  ));
  return (
    <div className="flex flex-col gap-2">
      {steps[0].messages.map((message, index) => (
        <TranscriptMessage key={index} message={message} />
      ))}
      {steps.length > 1 ? (
        <ToolCallGroup defaultOpen label={`Took ${steps.length} actions`}>
          {calls}
        </ToolCallGroup>
      ) : (
        calls
      )}
    </div>
  );
}

interface TranscriptProps {
  detail: TraceDetail;
  selected: number;
  onSelect: (index: number) => void;
  className?: string;
}

/**
 * The episode in reading order: the task, what the agent first saw, each turn's messages and
 * actions, then the episode's error if it ended with one. The verdict lives in the header.
 * Selecting a step elsewhere scrolls it into view here.
 */
export function Transcript({ detail, selected, onSelect, className }: TranscriptProps) {
  const { trace } = detail;
  const box = useRef<HTMLElement>(null);
  const moved = useRef(false);

  useEffect(() => {
    // Leave the task in view on open; follow the selection once it moves.
    if (!moved.current) {
      moved.current = true;
      return;
    }
    const container = box.current;
    const target = container?.querySelector<HTMLElement>(`[data-step="${selected + 1}"]`);
    if (!container || !target) return;
    const top =
      target.getBoundingClientRect().top - container.getBoundingClientRect().top + container.scrollTop;
    container.scrollTop = scrollToShow(container.scrollTop, container.clientHeight, top, target.offsetHeight);
  }, [selected]);

  return (
    <section
      ref={box}
      aria-label="Transcript"
      // Children keep their height: the pane scrolls instead of squeezing a card to nothing.
      className={cx(
        'scrollbar-thin flex flex-col gap-3 overflow-y-auto scroll-smooth pe-1 *:shrink-0',
        className,
      )}
    >
      <Block title="Task">
        <ExpandableText text={trace.task} />
      </Block>
      {trace.initial_observation?.content && (
        <Block title="Initial observation">
          <ExpandableText text={trace.initial_observation.content} mono />
        </Block>
      )}
      {trace.turns.map((turn) => (
        <Turn
          key={turn[0]}
          steps={turn.map((index) => trace.steps[index - 1])}
          selected={selected}
          onSelect={onSelect}
        />
      ))}
      {trace.steps.length === 0 && (
        <EmptyState icon={RiRouteLine} title="No actions recorded">
          {detail.finished_at === null
            ? 'The episode has not acted yet.'
            : 'The episode ended before acting.'}
        </EmptyState>
      )}
      {/* Without an end event the error is only the reader's placeholder; the header says what is known. */}
      {trace.error && detail.finished_at !== null && (
        <Notice tone="error">
          <span className="font-mono whitespace-pre-wrap">{trace.error}</span>
        </Notice>
      )}
    </section>
  );
}
