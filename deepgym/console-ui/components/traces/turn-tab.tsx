'use client';

import { Badge } from '@/components/affect/badge-clean';
import { EmptyState } from '@/components/ui/empty-state';
import { Notice } from '@/components/ui/notice';
import { TURN_KINDS, turnCommand, turnFailure, turnKind } from '@/lib/turns';
import type { CliTurn } from '@/lib/types';
import { cx } from '@/utils/cx';
import { ExpandableText } from './expandable-text';
import { Section } from './step-tab';
import { INSET, NOTE, SECTION_TITLE } from './styles';
import { NO_RESULT } from './turn-row';

/** What each kind of turn that is not a call holds, as its section is titled. */
const WORDS: Record<Exclude<CliTurn['kind'], 'call'>, string> = {
  said: 'Message',
  thought: 'Thinking',
  reply: 'Final reply',
};

/** What a call was given: its command alone when that is all, else every field as JSON. */
function inputText(turn: CliTurn): string {
  const command = turnCommand(turn);
  const fields = Object.keys(turn.input ?? {});
  return command !== null && fields.length === 1 ? command : JSON.stringify(turn.input, null, 2);
}

/** A text in the quiet box, whole, folded when long. */
function Inset({ text, mono }: { text: string; mono?: boolean }) {
  return (
    <div className={INSET}>
      <ExpandableText text={text} mono={mono} />
    </div>
  );
}

/**
 * The selected turn of a CLI run in full, as the Step tab shows a step: its kind and number, then
 * what the model said or thought, or the call: why it failed, what it was given and what came
 * back. Each section copies whole; long text folds but nothing is cut.
 */
export function TurnTab({ turns, selected }: { turns: CliTurn[]; selected: number }) {
  const turn = turns[selected];
  if (!turn) {
    return (
      <EmptyState title="No step to show">
        This run recorded no messages or calls. Open the Logs tab to see why.
      </EmptyState>
    );
  }
  const failure = turnFailure(turn);
  const given = turn.kind === 'call' ? inputText(turn) : null;
  return (
    <div className="flex flex-col gap-4">
      <header className="flex min-w-0 items-center gap-2">
        <Badge>{TURN_KINDS[turnKind(turn)]}</Badge>
        <h2 className={cx('min-w-0 truncate', SECTION_TITLE)}>
          Step {selected + 1}
          {turn.tool !== null && (
            <>
              , <span className="font-mono">{turn.tool}</span>
            </>
          )}
        </h2>
      </header>
      {turn.kind !== 'call' && (
        <Section title={WORDS[turn.kind]} copy={turn.text}>
          <Inset text={turn.text} />
        </Section>
      )}
      {failure && (
        <Section title="Error" copy={failure}>
          <Notice tone="error">
            <span className="font-mono whitespace-pre-wrap">{failure}</span>
          </Notice>
        </Section>
      )}
      {given !== null && (
        <Section title="Input" copy={given}>
          <Inset text={given} mono />
        </Section>
      )}
      {turn.kind === 'call' && (
        <Section title="Output" copy={turn.output || undefined}>
          {turn.returned ? <Inset text={turn.output ?? ''} mono /> : <p className={NOTE}>{NO_RESULT}</p>}
        </Section>
      )}
    </div>
  );
}
