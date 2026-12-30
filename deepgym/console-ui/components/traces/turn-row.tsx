'use client';

import { useId } from 'react';
import { TURN_KINDS, turnFailure, turnKind, turnNeutralEnding, turnPurpose } from '@/lib/turns';
import type { CliTurn } from '@/lib/types';
import { cx } from '@/utils/cx';
import { ExpandableText } from './expandable-text';
import { MoreLines } from './more-lines';
import { SELECTED, StepButton, StepNumber } from './step-button';
import { ActionWords, EndingNote, ExitMark, endingWords, FailedMark, ModelLine } from './step-row';
import { INSET, NOTE } from './styles';

/** What a call that never came back shows in place of its output. */
export const NO_RESULT = 'No result: the run ended before this call returned.';

/** What a screen reader hears for a turn: its number, what it did, its kind, and how it ended. */
const turnLabel = (turn: CliTurn, number: number, title: string): string =>
  [
    `Step ${number}`,
    title,
    TURN_KINDS[turnKind(turn)],
    endingWords(turnFailure(turn), turnNeutralEnding(turn)),
  ]
    .filter(Boolean)
    .join(', ');

interface TurnRowProps {
  turn: CliTurn;
  /** What it did, in a line (`turnTitles`). */
  title: string;
  /** Its 1-based number in the run. */
  number: number;
  selected: boolean;
  /** A picked kind leaves this turn out. */
  dimmed: boolean;
  /** Whether it opens to what came back from its call: not when the inspector beside the list shows that. */
  withOutput: boolean;
  onSelect: () => void;
}

/**
 * One turn of a CLI run as a step of the list, in the look of a step an agent took (`StepRow`): its
 * number, what it did in a line (`title`) and, under it, what the model said a command was for
 * (`turnPurpose`), in its own words. Selecting it opens it: the rest of what the model wrote, or
 * how the call ended and what came back from it, unless the inspector shows that (`withOutput`).
 */
export function TurnRow({ turn, title, number, selected, dimmed, withOutput, onSelect }: TurnRowProps) {
  const purposeId = useId();
  const purpose = turnPurpose(turn);
  const failure = turnFailure(turn);
  const ending = turnNeutralEnding(turn);
  const rest = turn.text.trim().split('\n').slice(1).join('\n').trim();
  const output = withOutput && turn.kind === 'call';
  const quiet = dimmed ? 'text-text-tertiary' : 'text-text-secondary';
  return (
    <li>
      <StepButton
        index={number}
        label={turnLabel(turn, number, title)}
        describedBy={purpose ? purposeId : undefined}
        selected={selected}
        onSelect={onSelect}
        className="grid min-h-8 grid-cols-[2rem_minmax(0,1fr)] items-baseline gap-x-2 px-4 py-1.5"
      >
        <StepNumber index={number} selected={selected} />
        <span className="flex min-w-0 flex-col gap-1">
          <span className="flex min-w-0 items-center gap-2">
            {/* Whole once open: a message's first line is all its title has. */}
            <ActionWords words={title} dimmed={dimmed} className={selected ? 'break-words' : 'truncate'} />
            <FailedMark failure={failure} dimmed={dimmed} />
            <ExitMark exit={ending} dimmed={dimmed} />
          </span>
          {purpose && <ModelLine id={purposeId} words={purpose} dimmed={dimmed} selected={selected} />}
        </span>
      </StepButton>
      {selected && (rest || failure || ending || output) && (
        // Under the row and in its look, so the open turn reads as one piece, as an open step does.
        <div className={cx(SELECTED, 'flex flex-col gap-1.5 pe-4 pb-2 ps-14')}>
          {rest && (
            <MoreLines
              text={rest}
              markdown={turn.kind !== 'thought'}
              className={cx('text-body-2-regular', quiet)}
            />
          )}
          <EndingNote failure={failure} exit={ending} />
          {output &&
            (turn.returned ? (
              <div className={INSET}>
                <ExpandableText text={turn.output ?? ''} mono name="output" />
              </div>
            ) : (
              <p className={NOTE}>{NO_RESULT}</p>
            ))}
        </div>
      )}
    </li>
  );
}
