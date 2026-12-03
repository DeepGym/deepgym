'use client';

import { useEffect, useRef } from 'react';
import { describeAction } from '@/components/replay/describe-action';
import { formatDuration } from '@/lib/format';
import { finalScoringMs, share, type TraceTiming, traceTiming } from '@/lib/timing';
import { failedSteps } from '@/lib/trace';
import type { Trace } from '@/lib/types';
import { cx } from '@/utils/cx';
import { followPick, rowKeys } from './picked-row';
import { EpisodeAxis, MEASURED } from './step-axis';
import { StepButton, StepNumber } from './step-button';
import { NOTE, NUMBER, SECTION, SECTION_TITLE } from './styles';

interface SummaryRow {
  label: string;
  value: string;
  note?: string;
  /** A part of the row above it. */
  nested?: boolean;
}

/**
 * The episode's time as rows: its total, what the trace measured inside actions and what it did
 * not. `scoringMs` is how long the final verifier said it ran after the last action, if it did.
 */
function summaryRows(timing: TraceTiming, scoringMs: number | null): SummaryRow[] {
  const ended = timing.after !== null;
  return [
    {
      label: 'Total',
      value: formatDuration(timing.total),
      note: ended ? undefined : 'Up to the end of the last action',
    },
    {
      label: 'Measured in actions',
      value: formatDuration(timing.measured),
      note: 'Each action with its observation and its step verifier',
    },
    {
      label: 'Not measured',
      value: formatDuration(timing.unmeasured),
      note: "It includes the model's time before each action, which the trace does not record",
    },
    { label: 'Before the first action', value: formatDuration(timing.first), nested: true },
    {
      label: 'After the last action',
      // No end event is not zero time: nothing says when, or whether, the episode ended.
      value: ended ? formatDuration(timing.after) : 'no end event yet',
      note:
        scoringMs === null
          ? undefined
          : `It includes final scoring; the final verifier reported ${formatDuration(scoringMs)}`,
      nested: true,
    },
  ];
}

interface TimingProps {
  trace: Trace;
  /** 0-based position of the selected step. */
  selected: number;
  onSelect: (position: number) => void;
}

/**
 * Every step from the slowest down, each with its share of the slowest one's time. A click selects
 * the step everywhere else. The rows are one tab stop: up and down arrows, Home and End move along
 * them.
 */
function SlowestSteps({ trace, timing, selected, onSelect }: TimingProps & { timing: TraceTiming }) {
  // Longest first; equal durations keep their order in the episode.
  const ranked = timing.steps
    .map((step, position) => ({ ...step, position }))
    .toSorted((a, b) => b.duration - a.duration);
  const list = useRef<HTMLOListElement>(null);
  const selectedIndex = trace.steps[selected]?.index;
  useEffect(() => {
    const row = list.current?.querySelector<HTMLElement>(`[data-step="${selectedIndex}"]`);
    if (list.current && row) followPick(list.current, '[data-step]', row);
  }, [selectedIndex]);
  const longest = ranked[0].duration;
  // The rows are in ranked order, the selection is a position in the episode.
  const onKeyDown = rowKeys(
    ranked.length,
    ranked.findIndex((step) => step.position === selected),
    (row) => onSelect(ranked[row].position),
  );
  return (
    <section aria-label="Slowest steps" className={SECTION}>
      <h2 className={SECTION_TITLE}>Slowest steps</h2>
      <ol ref={list} onKeyDown={onKeyDown} className="-mx-2 flex flex-col">
        {ranked.map((step) => {
          const action = describeAction(trace.steps[step.position].action);
          return (
            <li key={step.index}>
              <StepButton
                index={step.index}
                label={`Step ${step.index}, ${action}, took ${formatDuration(step.duration)}`}
                selected={step.position === selected}
                onSelect={() => onSelect(step.position)}
                className="grid h-8 grid-cols-[2rem_minmax(0,1fr)_minmax(4rem,30%)_3.5rem] items-center gap-x-2 rounded-md px-2"
              >
                <StepNumber index={step.index} selected={step.position === selected} />
                <span title={action} className="min-w-0 truncate text-body-2-medium text-text-primary">
                  {action}
                </span>
                <span aria-hidden className="flex h-2">
                  <span
                    // At least a sliver, so an instant action still shows in the ranking.
                    className={cx('min-w-0.5', MEASURED)}
                    style={{ width: share(step.duration, longest) }}
                  />
                </span>
                <span className="text-end text-caption-1-medium text-text-secondary tabular-nums">
                  {formatDuration(step.duration)}
                </span>
              </StepButton>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

/**
 * Where the episode's time went, as two sections of the Info tab: what the trace measured inside
 * actions and what it did not measure, in numbers and then drawn on one axis, then every step
 * from the slowest down. Time outside actions is never given to the model or to anything else,
 * since nothing recorded what filled it. This is the one place a trace page draws time.
 */
export function Timing({ trace, selected, onSelect }: TimingProps) {
  const timing = traceTiming(trace);
  if (timing.steps.length === 0) {
    return (
      <section aria-label="Timing" className={SECTION}>
        <h2 className={SECTION_TITLE}>Timing</h2>
        {/* No end event: the episode may only not have acted yet, so nothing is said to have gone wrong. */}
        <p className={NOTE}>
          {trace.finished_at === null
            ? 'Steps are timed here as the episode acts.'
            : 'This trace has no steps, so nothing was timed.'}
        </p>
      </section>
    );
  }
  return (
    <>
      <section aria-label="Timing" className={SECTION}>
        <h2 className={SECTION_TITLE}>Timing</h2>
        <dl className="grid grid-cols-[auto_auto_minmax(0,1fr)] gap-x-4 gap-y-2">
          {summaryRows(timing, finalScoringMs(trace, timing)).map(({ label, value, note, nested }) => (
            <div key={label} className="col-span-3 grid grid-cols-subgrid items-baseline">
              <dt className={cx('text-caption-1-medium text-text-tertiary', nested && 'ps-3')}>{label}</dt>
              <dd className={cx('text-end', NUMBER)}>{value}</dd>
              {note && (
                // Under its row on a phone, where a third column would be a few words wide.
                <dd className="text-caption-1-regular text-text-secondary max-sm:col-span-3">{note}</dd>
              )}
            </div>
          ))}
        </dl>
        <EpisodeAxis timing={timing} failed={new Set(failedSteps(trace.steps))} />
      </section>
      <SlowestSteps trace={trace} timing={timing} selected={selected} onSelect={onSelect} />
    </>
  );
}
