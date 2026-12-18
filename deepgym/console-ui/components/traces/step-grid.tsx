import type { KeyboardEventHandler } from 'react';
import { describeAction } from '@/components/replay/describe-action';
import { stepExit, stepFailure } from '@/lib/trace';
import type { TraceStep } from '@/lib/types';
import { cx } from '@/utils/cx';
import { StepButton, StepNumber } from './step-button';
import { ActionWords, DIMMED, ExitMark, FailedMark, stepLabel } from './step-row';
import { StepShot } from './step-shot';

interface StepGridProps {
  steps: TraceStep[];
  /** API path of the screen each step left, by position; null where a step left none. */
  shots: (string | null)[];
  /** The positions a picked kind leaves out. */
  dimmed: ReadonlySet<number>;
  /** The position of the selected step. */
  selected: number;
  onSelect: (position: number) => void;
  /** The keys that move the selection along the steps. */
  onKeyDown: KeyboardEventHandler;
}

/**
 * Every step at once, as a sheet of the screens they left: under each screen, the step's number
 * and what it did. A click on a cell selects its step. As many cells go on a line as the pane has
 * room for, so a wider pane shows more of the episode at a glance. A step that left no screen
 * keeps its cell, and the cell says so: the sheet never skips a step.
 */
export function StepGrid({ steps, shots, dimmed, selected, onSelect, onKeyDown }: StepGridProps) {
  return (
    <ol className="grid grid-cols-[repeat(auto-fill,minmax(9rem,1fr))] gap-1 p-2" onKeyDown={onKeyDown}>
      {steps.map((step, position) => (
        <li key={step.index} className="min-w-0">
          <StepButton
            index={step.index}
            label={stepLabel(step)}
            selected={position === selected}
            onSelect={() => onSelect(position)}
            className="flex h-full flex-col gap-1 rounded-md p-1"
          >
            <StepShot path={shots[position]} className={cx(dimmed.has(position) && DIMMED)} />
            <span className="flex min-w-0 items-baseline gap-1.5">
              <StepNumber index={step.index} selected={position === selected} />
              <ActionWords
                words={describeAction(step.action)}
                dimmed={dimmed.has(position)}
                className="line-clamp-2 break-words"
              />
              <FailedMark failure={stepFailure(step)} dimmed={dimmed.has(position)} />
              <ExitMark exit={stepExit(step)} dimmed={dimmed.has(position)} />
            </span>
          </StepButton>
        </li>
      ))}
    </ol>
  );
}
