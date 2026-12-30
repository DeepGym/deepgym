'use client';

import { Badge } from '@/components/affect/badge-clean';
import { EmptyState } from '@/components/ui/empty-state';
import { Markdown } from '@/components/ui/markdown';
import { TURN_KINDS, toolName, turnCommand, turnFailure, turnKind, turnNeutralEnding } from '@/lib/turns';
import type { CliTurn } from '@/lib/types';
import { cx } from '@/utils/cx';
import { ExpandableText } from './expandable-text';
import { EndingSection, Section } from './step-tab';
import { INSET, NOTE, SECTION_TITLE } from './styles';
import { NO_RESULT } from './turn-row';

/** What each kind of turn that is not a call holds, as its section is titled. */
const WORDS: Record<Exclude<CliTurn['kind'], 'call'>, string> = {
  said: 'Message',
  thought: 'Thinking',
  reply: 'Final reply',
};

/** What a call was given, as the Input section shows it. */
interface CallInput {
  /** A command as it ran, whole; any other call's fields as JSON. */
  given: string;
  /** What the model said a command was for (a Claude Code `Bash` call's `description`), whole. */
  purpose: string | null;
  /** A command's fields besides those two, as JSON; null when it has none. */
  others: string | null;
}

function callInput(turn: CliTurn): CallInput {
  const command = turnCommand(turn);
  if (command === null) return { given: JSON.stringify(turn.input, null, 2), purpose: null, others: null };
  const { command: _command, description, ...others } = turn.input ?? {};
  return {
    given: command,
    purpose: typeof description === 'string' && description.trim() ? description.trim() : null,
    others: Object.keys(others).length > 0 ? JSON.stringify(others, null, 2) : null,
  };
}

/** A text in the quiet box, whole, folded when long. */
function Inset({ text, name, mono }: { text: string; name: string; mono?: boolean }) {
  return (
    <div className={INSET}>
      <ExpandableText text={text} mono={mono} name={name} />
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
  const input = turn.kind === 'call' ? callInput(turn) : null;
  return (
    <div className="flex flex-col gap-4">
      <header className="flex min-w-0 items-center gap-2">
        <Badge>{TURN_KINDS[turnKind(turn)]}</Badge>
        <h2 className={cx('min-w-0 truncate', SECTION_TITLE)}>
          Step {selected + 1}
          {turn.tool !== null && (
            <>
              , <span className="font-mono">{toolName(turn.tool)}</span>
            </>
          )}
        </h2>
      </header>
      {turn.kind !== 'call' && (
        <Section title={WORDS[turn.kind]} copy={turn.text}>
          {/* What the model wrote to be read is Markdown; its thinking is a note to itself. */}
          {turn.kind === 'thought' ? (
            <Inset text={turn.text} name="thinking" />
          ) : (
            <Markdown source={turn.text} className="text-body-2-regular text-text-primary" />
          )}
        </Section>
      )}
      <EndingSection failure={turnFailure(turn)} exit={turnNeutralEnding(turn)} />
      {input && (
        <Section title="Input" copy={input.given}>
          {input.purpose && <p className={cx(NOTE, 'break-words whitespace-pre-wrap')}>{input.purpose}</p>}
          <Inset text={input.given} name="input" mono />
        </Section>
      )}
      {input?.others && (
        <Section title="Other fields" copy={input.others}>
          <Inset text={input.others} name="other fields" mono />
        </Section>
      )}
      {turn.kind === 'call' && (
        <Section title="Output" copy={turn.output || undefined}>
          {turn.returned ? (
            <Inset text={turn.output ?? ''} name="output" mono />
          ) : (
            <p className={NOTE}>{NO_RESULT}</p>
          )}
        </Section>
      )}
    </div>
  );
}
