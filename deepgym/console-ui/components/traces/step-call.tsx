'use client';

import {
  type RemixiconComponentType,
  RiCameraLine,
  RiCursorLine,
  RiDragMove2Line,
  RiFileEditLine,
  RiFlagLine,
  RiKeyboardLine,
  RiMouseLine,
  RiTerminalBoxLine,
  RiTimeLine,
  RiToolsLine,
} from '@remixicon/react';
import { Focusable } from 'react-aria-components';
import { ToolCallCard, type ToolCallCardProps } from '@/components/affect/tool-call-card';
import { Chip } from '@/components/base/badges/chip';
import { Tooltip, TooltipTrigger } from '@/components/base/tooltip/tooltip';
import { actionArgs, actionDetail, actionName } from '@/components/replay/describe-action';
import { ScoreChip } from '@/components/ui/status-badge';
import { stepFailure } from '@/lib/trace';
import type { TraceStep } from '@/lib/types';
import { cx } from '@/utils/cx';

const ICONS: Record<string, RemixiconComponentType> = {
  code: RiTerminalBoxLine,
  bash: RiTerminalBoxLine,
  cli: RiTerminalBoxLine,
  write_file: RiFileEditLine,
  type: RiKeyboardLine,
  key: RiKeyboardLine,
  scroll: RiMouseLine,
  drag: RiDragMove2Line,
  screenshot: RiCameraLine,
  wait: RiTimeLine,
  done: RiFlagLine,
  tool: RiToolsLine,
};

/** The ToolCallCard props of one step: status from its failure, its arguments, and its output as the result. */
export function stepCardProps(step: TraceStep): ToolCallCardProps {
  const { action } = step;
  const failure = stepFailure(step);
  const Icon = ICONS[action.action_type] ?? RiCursorLine;
  const isTool = action.action_type === 'tool';
  return {
    name: actionName(action),
    summary: isTool ? JSON.stringify(action.arguments) : actionDetail(action),
    // Wrapped so the card's stroke-only icon styles leave this filled glyph alone.
    icon: (
      <span className="flex">
        <Icon className="size-4" />
      </span>
    ),
    status: failure ? 'error' : 'success',
    error: failure ?? undefined,
    args: actionArgs(action),
    result: step.observation?.content || undefined,
    duration: step.duration_ms,
    defaultOpen: failure !== null,
  };
}

/** The step's reward (or that its step verifier gave no verdict), the verifier's details, and whether it ended the episode. */
function StepNotes({ step }: { step: TraceStep }) {
  const details = step.step_verifier?.details;
  const done = step.observation?.done;
  if (step.reward === null && !step.step_verifier && !done) return null;
  return (
    <div className="flex flex-wrap items-center gap-1.5 px-1 text-caption-1-medium text-text-secondary">
      {step.reward !== null ? (
        <>
          <span className="text-text-tertiary">step reward</span>
          <ScoreChip score={step.reward} />
        </>
      ) : (
        step.step_verifier && (
          <Chip variant="caption" color="yellow">
            no step verdict
          </Chip>
        )
      )}
      {typeof details === 'string' && details && <span className="break-words">{details}</span>}
      {done && (
        <Chip variant="caption" color="neutral">
          ended the episode
        </Chip>
      )}
    </div>
  );
}

interface StepCallProps extends ToolCallCardProps {
  step: TraceStep;
  selected: boolean;
  /** Select this step by its 0-based position. */
  onSelect: (index: number) => void;
}

/**
 * One step: a numbered button that selects it (the selected one on the hover surface), its
 * ToolCallCard and its reward notes. Takes the card's props itself, so a ToolCallGroup around
 * several of these can read their status and timing.
 */
export function StepCall({ step, selected, onSelect, ...card }: StepCallProps) {
  return (
    <div data-step={step.index} className="grid grid-cols-[2rem_minmax(0,1fr)] items-start gap-2">
      <TooltipTrigger>
        <Focusable>
          <button
            type="button"
            aria-label={`Select step ${step.index}`}
            aria-current={selected ? 'step' : undefined}
            onClick={() => onSelect(step.index - 1)}
            className={cx(
              'mt-2 h-7 cursor-pointer rounded-lg font-mono text-caption-1-medium tabular-nums outline-none transition-colors focus-visible:ring-2 focus-visible:ring-border-focus-ring',
              selected
                ? 'bg-background-secondary-hover text-text-primary'
                : 'text-text-tertiary hover:bg-background-secondary-hover hover:text-text-primary',
            )}
          >
            {step.index}
          </button>
        </Focusable>
        <Tooltip>Show step {step.index} on the timeline, screen and files</Tooltip>
      </TooltipTrigger>
      <div className="flex min-w-0 flex-col gap-1.5">
        <ToolCallCard {...card} />
        <StepNotes step={step} />
      </div>
    </div>
  );
}
