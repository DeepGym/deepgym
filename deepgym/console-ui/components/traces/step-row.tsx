'use client';

import { RiErrorWarningFill } from '@remixicon/react';
import { useId } from 'react';
import { ACTION_KINDS, actionKind, describeAction } from '@/components/replay/describe-action';
import { firstLine, formatScore } from '@/lib/format';
import { stepExit, stepFailure } from '@/lib/trace';
import type { TraceStep } from '@/lib/types';
import { cx } from '@/utils/cx';
import { ExpandableText } from './expandable-text';
import { MoreLines } from './more-lines';
import { SELECTED, StepButton, StepNumber } from './step-button';
import { StepShot } from './step-shot';
import { INSET, NOTE } from './styles';

/**
 * A step a picked kind leaves out stays where it is, grayed: its screen and its failed mark lose
 * their color and some of their strength, its action is in the secondary tone and the lighter
 * weight (`ActionWords`), and its other words are in the muted tone. Nothing of it is faded out of
 * sight, and the button itself is not faded: its focus ring keeps its strength, and it can still
 * be selected.
 */
export const DIMMED = 'opacity-60 grayscale';

/**
 * How a step ended, as a screen reader hears it: "failed", "exit code 1", "blocked", or nothing
 * when it went through.
 */
export const endingWords = (failure: string | null, exit: string | null): string | null =>
  failure ? 'failed' : exit && firstLine(exit).toLowerCase();

/** What a screen reader hears for a step: its number, what it did, its kind, and how it went. */
export function stepLabel(step: TraceStep): string {
  const kind = actionKind(step.action);
  return [
    `Step ${step.index}`,
    describeAction(step.action),
    // The kind a step is picked out by is not left to how it looks.
    kind && ACTION_KINDS[kind],
    endingWords(stepFailure(step), stepExit(step)),
    step.reward !== null && `step reward ${formatScore(step.reward)}`,
  ]
    .filter(Boolean)
    .join(', ');
}

interface ActionWordsProps {
  /** What the step did, in plain words (`describeAction`, or a CLI run's `turnTitles`). */
  words: string;
  dimmed: boolean;
  /** How the words keep to their room: one line, or the two a grid cell has. */
  className: string;
}

/** What a step did, in plain words, with the whole of it on hover. */
export function ActionWords({ words, dimmed, className }: ActionWordsProps) {
  return (
    <span
      title={words}
      className={cx(
        'min-w-0',
        dimmed ? 'text-body-2-regular text-text-secondary' : 'text-body-2-medium text-text-primary',
        className,
      )}
    >
      {words}
    </span>
  );
}

interface ModelLineProps {
  /** For the row's button to be described by. */
  id: string;
  words: string;
  dimmed: boolean;
  selected: boolean;
}

/** A line the model wrote about a step, quiet under what the step did: cut to the row, whole once open. */
export function ModelLine({ id, words, dimmed, selected }: ModelLineProps) {
  return (
    <span
      id={id}
      className={cx(
        'text-body-2-regular',
        dimmed ? 'text-text-tertiary' : 'text-text-secondary',
        selected ? 'break-words' : 'truncate',
      )}
    >
      {words}
    </span>
  );
}

/** The mark of a step that failed, with why (`failure`) on hover; nothing for a step that did not. */
export function FailedMark({ failure, dimmed }: { failure: string | null; dimmed: boolean }) {
  if (!failure) return null;
  return (
    <span title={failure} className={cx('flex shrink-0', dimmed && DIMMED)}>
      <RiErrorWarningFill aria-hidden className="size-3.5 text-verdict-fail" />
      <span className="sr-only">failed</span>
    </span>
  );
}

/**
 * The mark of a step that ended in the neutral tone: a command that exited with a code other than
 * 0, since it ran, or a web lookup the sandbox blocked (`turnNeutralEnding`). The first line of
 * `exit`, and all of it on hover; nothing for any other step.
 */
export function ExitMark({ exit, dimmed }: { exit: string | null; dimmed: boolean }) {
  if (!exit) return null;
  return (
    <span
      title={exit}
      className={cx(
        'shrink-0 text-caption-1-medium tabular-nums',
        dimmed ? 'text-text-tertiary' : 'text-text-secondary',
      )}
    >
      {firstLine(exit)}
    </span>
  );
}

/** Under an open step: why it failed, in the fail color, or how it ended in the neutral tone (`ExitMark`). */
export function EndingNote({ failure, exit }: { failure: string | null; exit: string | null }) {
  const text = failure ?? exit;
  if (!text) return null;
  return (
    <p
      className={cx(
        'break-words font-mono text-body-2-regular whitespace-pre-wrap',
        failure ? 'text-verdict-fail' : 'text-text-secondary',
      )}
    >
      {text}
    </p>
  );
}

interface StepRowProps {
  step: TraceStep;
  /** What the model wrote in the reply that led to the step (`stepReplies`); null when the trace recorded no reply. */
  reply: string | null;
  /** Whether any step of the run has a model message. A run with none says so once, above its steps. */
  runHasReplies: boolean;
  /** API path of the screen the step left; null when it left none. */
  shot: string | null;
  selected: boolean;
  /** A picked kind leaves this step out. */
  dimmed: boolean;
  /** Whether it opens to what came back from it: not when the inspector beside the list shows that. */
  withOutput: boolean;
  onSelect: () => void;
}

/**
 * One step of the list: its number, what it did in plain words, the first line of the model's
 * message that led to it, and the screen it left. Selecting the step opens it: that line is shown
 * whole, the rest of the message one click away, why the step failed, and under the screen what
 * came back from it, unless the inspector beside the list shows that (`withOutput`). A step with no
 * message, in a run where other steps have one, says so when it opens. A step nothing judged shows
 * no reward, never a 0.
 */
export function StepRow({
  step,
  reply,
  runHasReplies,
  shot,
  selected,
  dimmed,
  withOutput,
  onSelect,
}: StepRowProps) {
  const replyId = useId();
  const noReply = reply === null && runHasReplies;
  const [said, ...more] = (reply ?? '').split('\n');
  const rest = more.join('\n').trim();
  const failure = stepFailure(step);
  const exit = stepExit(step);
  const output = withOutput ? step.observation?.content : null;
  const quiet = dimmed ? 'text-text-tertiary' : 'text-text-secondary';
  return (
    <li>
      <StepButton
        index={step.index}
        label={stepLabel(step)}
        describedBy={said ? replyId : undefined}
        selected={selected}
        onSelect={onSelect}
        className="grid min-h-8 grid-cols-[2rem_minmax(0,1fr)] items-baseline gap-x-2 px-4 py-1.5"
      >
        <StepNumber index={step.index} selected={selected} />
        <span className="flex min-w-0 flex-col gap-1">
          <span className="flex min-w-0 items-center gap-2">
            <ActionWords words={describeAction(step.action)} dimmed={dimmed} className="truncate" />
            <FailedMark failure={failure} dimmed={dimmed} />
            <ExitMark exit={exit} dimmed={dimmed} />
            {step.reward !== null && (
              // A number to read, not a verdict, so it takes no verdict color: most steps of a
              // passing episode earn little or nothing.
              <span className="shrink-0 text-caption-1-medium text-text-tertiary">
                reward{' '}
                <span className={cx('tabular-nums', dimmed ? 'text-text-tertiary' : 'text-text-primary')}>
                  {formatScore(step.reward)}
                </span>
              </span>
            )}
          </span>
          {said && <ModelLine id={replyId} words={said} dimmed={dimmed} selected={selected} />}
          {shot && <StepShot path={shot} className={cx('max-w-md', dimmed && DIMMED)} />}
        </span>
      </StepButton>
      {selected && (noReply || rest || failure || exit || output) && (
        // Under the row and in its look, so the open step reads as one piece. Outside its button:
        // the rest of the message and long output fold behind controls of their own.
        <div className={cx(SELECTED, 'flex flex-col gap-1.5 pe-4 pb-2 ps-14')}>
          {noReply && <p className={NOTE}>No model message was recorded for this step.</p>}
          {rest && <MoreLines text={rest} className={cx('text-body-2-regular', quiet)} />}
          <EndingNote failure={failure} exit={exit} />
          {output && (
            <div className={INSET}>
              <ExpandableText text={output} mono name="output" />
            </div>
          )}
        </div>
      )}
    </li>
  );
}
