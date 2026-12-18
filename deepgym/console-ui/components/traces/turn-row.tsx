'use client';

import { useId } from 'react';
import { TURN_KINDS, turnFailure, turnKind, turnPurpose } from '@/lib/turns';
import type { CliTurn } from '@/lib/types';
import { cx } from '@/utils/cx';
import { ExpandableText } from './expandable-text';
import { MoreLines } from './more-lines';
import { SELECTED, StepButton, StepNumber } from './step-button';
import { ActionWords, FailedMark, ModelLine } from './step-row';
import { INSET, NOTE } from './styles';

/** What a call that never came back shows in place of its output. */
export const NO_RESULT = 'No result: the run ended before this call returned.';

/** What a screen reader hears for a turn: its number, what it did, its kind, and whether it failed. */
const turnLabel = (turn: CliTurn, number: number, title: string): string =>
  [`Step ${number}`, title, TURN_KINDS[turnKind(turn)], turnFailure(turn) && 'failed']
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
  onSelect: () => void;
}

/**
 * One turn of a CLI run as a step of the list, in the look of a step an agent took (`StepRow`): its
 * number, what it did in a line (`title`) and, under it, what the model said a command was for
 * (`turnPurpose`), in its own words. Selecting it opens it: the rest of what the model wrote, or
 * why the call failed and what came back from it.
 */
export function TurnRow({ turn, title, number, selected, dimmed, onSelect }: TurnRowProps) {
  const purposeId = useId();
  const purpose = turnPurpose(turn);
  const failure = turnFailure(turn);
  const rest = turn.text.trim().split('\n').slice(1).join('\n').trim();
  const call = turn.kind === 'call';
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
          </span>
          {purpose && <ModelLine id={purposeId} words={purpose} dimmed={dimmed} selected={selected} />}
        </span>
      </StepButton>
      {selected && (rest || call) && (
        // Under the row and in its look, so the open turn reads as one piece, as an open step does.
        <div className={cx(SELECTED, 'flex flex-col gap-1.5 pe-4 pb-2 ps-14')}>
          {rest && <MoreLines text={rest} className={cx('text-body-2-regular', quiet)} />}
          {failure && (
            <p className="break-words font-mono text-body-2-regular whitespace-pre-wrap text-verdict-fail">
              {failure}
            </p>
          )}
          {call && turn.returned && (
            <div className={INSET}>
              <ExpandableText text={turn.output ?? ''} mono />
            </div>
          )}
          {call && !turn.returned && <p className={NOTE}>{NO_RESULT}</p>}
        </div>
      )}
    </li>
  );
}
