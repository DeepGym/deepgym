'use client';

import { RiTimerLine } from '@remixicon/react';
import { type KeyboardEvent, useMemo } from 'react';
import { Chip } from '@/components/base/badges/chip';
import { actionDetail, actionName } from '@/components/replay/describe-action';
import { EmptyState } from '@/components/ui/empty-state';
import { formatDuration } from '@/lib/format';
import { traceTiming } from '@/lib/timing';
import { stepFailure } from '@/lib/trace';
import type { Trace } from '@/lib/types';
import { cx } from '@/utils/cx';

const AGENT = 'bg-chart-cursor';
const ENVIRONMENT = 'bg-chart-1';

/** Share of `total` as a CSS percentage; a zero-length episode draws nothing. */
const pct = (part: number, total: number) => `${total > 0 ? (part / total) * 100 : 0}%`;

function Summary({ label, value, swatch }: { label: string; value: string; swatch?: string }) {
  return (
    <div className="flex items-center gap-1.5">
      {swatch && <span aria-hidden className={cx('size-2.5 rounded-full', swatch)} />}
      <span className="text-text-tertiary">{label}</span>
      <span className="font-mono text-text-primary tabular-nums">{value}</span>
    </div>
  );
}

interface TimingTabProps {
  trace: Trace;
  /** 0-based position of the selected step. */
  selected: number;
  onSelect: (index: number) => void;
}

/**
 * Where the episode's time went, as a waterfall on one time axis: per step, the agent's turn
 * since the previous action ended, then the action itself. The longest action is marked; a
 * click selects the step everywhere else. The rows are one tab stop: up and down arrows, Home
 * and End move the selection.
 */
export function TimingTab({ trace, selected, onSelect }: TimingTabProps) {
  const timing = useMemo(() => traceTiming(trace), [trace]);
  if (timing.steps.length === 0) {
    return (
      <EmptyState icon={RiTimerLine} title="No actions to time">
        Each action's time and the agent's time before it show here once the episode acts.
      </EmptyState>
    );
  }
  const { total } = timing;
  const onKeyDown = (event: KeyboardEvent<HTMLOListElement>) => {
    const keys: Record<string, number> = {
      ArrowDown: selected + 1,
      ArrowUp: selected - 1,
      Home: 0,
      End: timing.steps.length - 1,
    };
    if (!(event.key in keys)) return;
    event.preventDefault();
    const next = Math.min(timing.steps.length - 1, Math.max(0, keys[event.key]));
    onSelect(next);
    event.currentTarget.querySelectorAll('button')[next]?.focus();
  };
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-caption-1-medium">
        <Summary label={timing.after === null ? 'So far' : 'Episode'} value={formatDuration(total)} />
        <Summary label="Before the first action" value={formatDuration(timing.first)} />
        <Summary label="Agent between actions" value={formatDuration(timing.agent)} swatch={AGENT} />
        <Summary label="Actions" value={formatDuration(timing.environment)} swatch={ENVIRONMENT} />
        <Summary
          label="After the last action"
          value={timing.after === null ? 'still running' : formatDuration(timing.after)}
        />
      </div>
      <ol aria-label="Step timing" onKeyDown={onKeyDown} className="-mx-2 flex flex-col">
        {timing.steps.map((step, at) => {
          const source = trace.steps[at];
          const name = actionName(source.action);
          const detail = actionDetail(source.action);
          const failed = stepFailure(source) !== null;
          const isSelected = at === selected;
          return (
            <li key={step.index}>
              <button
                type="button"
                tabIndex={isSelected ? 0 : -1}
                aria-current={isSelected ? 'step' : undefined}
                aria-label={`Step ${step.index}, ${name}: agent ${formatDuration(step.start - step.agentStart)}, action ${formatDuration(step.duration)}${failed ? ', failed' : ''}`}
                onClick={() => onSelect(at)}
                className={cx(
                  'grid w-full cursor-pointer grid-cols-[2rem_minmax(0,1fr)_auto] items-center gap-x-2 gap-y-1 rounded-lg px-2 py-1.5 text-start outline-none motion-safe:transition-colors focus-visible:ring-2 focus-visible:ring-border-focus-ring',
                  isSelected ? 'bg-background-secondary-hover' : 'hover:bg-background-secondary-hover',
                )}
              >
                <span
                  className={cx(
                    'font-mono text-caption-1-medium tabular-nums',
                    isSelected ? 'text-text-primary' : 'text-text-tertiary',
                  )}
                >
                  {step.index}
                </span>
                <span className="flex min-w-0 items-center gap-1.5">
                  <span className="shrink-0 font-mono text-body-2-medium text-text-primary">{name}</span>
                  {detail && (
                    <span title={detail} className="min-w-0 truncate text-body-2-regular text-text-secondary">
                      {detail}
                    </span>
                  )}
                  {failed && (
                    <Chip variant="caption" color="rose" className="shrink-0">
                      failed
                    </Chip>
                  )}
                  {at === timing.slowest && timing.steps.length > 1 && (
                    <Chip variant="caption" color="neutral" className="shrink-0 gap-1">
                      <RiTimerLine aria-hidden className="size-3" />
                      longest
                    </Chip>
                  )}
                </span>
                <span className="font-mono text-caption-1-medium text-text-secondary tabular-nums">
                  {formatDuration(step.duration)}
                </span>
                <span aria-hidden className="relative col-start-2 col-end-4 h-2">
                  <span
                    className={cx('absolute inset-y-0 rounded-full', AGENT)}
                    style={{
                      left: pct(step.agentStart, total),
                      width: pct(step.start - step.agentStart, total),
                    }}
                  />
                  <span
                    // At least a sliver, so an instant action still shows where it happened.
                    className={cx('absolute inset-y-0 min-w-0.5 rounded-full', ENVIRONMENT)}
                    style={{ left: pct(step.start, total), width: pct(step.duration, total) }}
                  />
                </span>
              </button>
            </li>
          );
        })}
      </ol>
      <div
        aria-hidden
        className="ms-10 flex justify-between font-mono text-caption-2-medium text-text-tertiary tabular-nums"
      >
        <span>0</span>
        <span>{formatDuration(total / 2)}</span>
        <span>{formatDuration(total)}</span>
      </div>
    </div>
  );
}
