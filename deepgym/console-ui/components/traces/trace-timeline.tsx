'use client';

import { RiErrorWarningLine } from '@remixicon/react';
import { Focusable } from 'react-aria-components';
import { Button } from '@/components/base/buttons/button';
import { Kbd } from '@/components/base/kbd/kbd';
import { Tooltip, TooltipTrigger } from '@/components/base/tooltip/tooltip';
import { describeAction } from '@/components/replay/describe-action';
import { PlayControls } from '@/components/replay/play-controls';
import { StepTimeline, TONE } from '@/components/replay/step-timeline';
import { formatScore } from '@/lib/format';
import type { StepTone, TimelineMark } from '@/lib/timeline';
import { nextFailedStep, stepFailure, traceStepTone } from '@/lib/trace';
import type { TraceStep } from '@/lib/types';
import { useHotkey } from '@/lib/use-hotkey';
import type { Stepper } from '@/lib/use-stepper';
import { cx } from '@/utils/cx';

const LEGEND: [StepTone, string][] = [
  ['good', 'reward 0.8+'],
  ['warn', '0.5 to 0.8'],
  ['bad', 'below 0.5'],
  ['error', 'error'],
  ['unscored', 'no step verdict'],
  ['neutral', 'no step reward'],
];

function mark(step: TraceStep): TimelineMark {
  const reward = step.reward === null ? '' : `, reward ${formatScore(step.reward)}`;
  const failure = stepFailure(step);
  return {
    key: String(step.index),
    label: String(step.index),
    title: `Step ${step.index}: ${describeAction(step.action)}${reward}${failure ? `. ${failure}` : ''}`,
    tone: traceStepTone(step),
  };
}

/** How many steps failed, as a button that jumps to the next one; e and shift+e jump forward and back. */
function FailedSteps({ steps, stepper }: { steps: TraceStep[]; stepper: Stepper }) {
  const count = steps.filter((step) => stepFailure(step) !== null).length;
  const jump = (direction: 1 | -1) => {
    const next = nextFailedStep(steps, stepper.index, direction);
    if (next !== null) stepper.select(next);
  };
  useHotkey('e', () => jump(1), count > 0);
  useHotkey('E', () => jump(-1), count > 0);
  if (count === 0) return null;
  return (
    <TooltipTrigger>
      <Focusable>
        <Button
          size="small"
          variant="secondary"
          leadingIcon={RiErrorWarningLine}
          aria-label={`Next failed step, ${count} failed`}
          onClick={() => jump(1)}
          className="font-mono tabular-nums"
        >
          {count} failed
        </Button>
      </Focusable>
      <Tooltip>
        Next failed step <Kbd>e</Kbd>, previous <Kbd>shift</Kbd>
        <Kbd>e</Kbd>
      </Tooltip>
    </TooltipTrigger>
  );
}

/** The bottom scrubber: play controls, one block per step coloured by reward, error or no verdict, a jump to failed steps, and a legend. */
export function TraceTimeline({ steps, stepper }: { steps: TraceStep[]; stepper: Stepper }) {
  return (
    <div className="sticky bottom-0 z-10 mt-4 flex flex-col gap-1 rounded-2xl border border-separator-border bg-background-primary-default px-3 py-2">
      <div className="flex flex-wrap items-center gap-2">
        <PlayControls stepper={stepper} />
        <StepTimeline marks={steps.map(mark)} index={stepper.index} onSelect={stepper.select} follow />
        <span className="font-mono text-caption-1-medium text-text-secondary tabular-nums">
          {stepper.index + 1}/{steps.length}
        </span>
        <FailedSteps steps={steps} stepper={stepper} />
      </div>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-caption-2-medium text-text-tertiary">
        {LEGEND.map(([tone, label]) => (
          <span key={tone} className="flex items-center gap-1">
            <span aria-hidden className={cx('size-2.5 rounded-full', TONE[tone])} />
            {label}
          </span>
        ))}
        <span className="ms-auto hidden items-center gap-1 md:flex">
          <Kbd>←</Kbd>
          <Kbd>→</Kbd> step <Kbd>space</Kbd> play
          {steps.some((step) => stepFailure(step) !== null) && (
            <>
              {' '}
              <Kbd>e</Kbd> failed
            </>
          )}
        </span>
      </div>
    </div>
  );
}
