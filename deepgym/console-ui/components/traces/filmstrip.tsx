'use client';

import type { TraceStep } from '@/lib/types';
import { StepButton, StepNumber } from './step-button';
import { stepLabel } from './step-row';
import { StepShot } from './step-shot';
import { useStepScroll } from './use-step-scroll';

interface FilmstripProps {
  steps: TraceStep[];
  /** API path of the screen each step left, by position; a step that left none has no thumb. */
  shots: (string | null)[];
  /** The position of the selected step. */
  selected: number;
  onSelect: (position: number) => void;
}

/**
 * The screens of the trace in one row under the frame, each under the number of the step that
 * left it, as the step list numbers it. A click on one selects its step. The selected step's is
 * marked and kept in view, and only the thumbs in view ask for their screenshot.
 */
export function Filmstrip({ steps, shots, selected, onSelect }: FilmstripProps) {
  const strip = useStepScroll<HTMLFieldSetElement>(steps[selected]?.index, 'across');
  return (
    <fieldset
      ref={strip}
      aria-label="Filmstrip"
      className="scrollbar-thin flex min-w-0 gap-1 overflow-x-auto pb-1"
    >
      {steps.map((step, position) => {
        const path = shots[position];
        return (
          path && (
            <StepButton
              key={step.index}
              index={step.index}
              label={stepLabel(step)}
              selected={position === selected}
              onSelect={() => onSelect(position)}
              className="flex w-28 shrink-0 flex-col gap-1 rounded-md p-1"
            >
              <StepShot path={path} />
              <StepNumber index={step.index} selected={position === selected} />
            </StepButton>
          )
        );
      })}
    </fieldset>
  );
}
