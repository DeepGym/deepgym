'use client';

import { type ReactNode, useState } from 'react';
import { Badge } from '@/components/affect/badge-clean';
import { CodeBlock } from '@/components/affect/code-block-clean';
import { ACTION_KINDS, actionArgs, actionKind, actionName } from '@/components/replay/describe-action';
import { CopyButton } from '@/components/ui/copy-button';
import { EmptyState } from '@/components/ui/empty-state';
import { Notice } from '@/components/ui/notice';
import { plural } from '@/lib/format';
import { isLongLog } from '@/lib/log-pages';
import { readReply, shownJson } from '@/lib/reply';
import { stepExit, stepFailure } from '@/lib/trace';
import type { Observation, Trace, TraceDetail, TraceMessage, TraceStep } from '@/lib/types';
import { cx } from '@/utils/cx';
import { ExpandableText } from './expandable-text';
import { LongLog } from './long-log';
import { MoreLines } from './more-lines';
import { StepFacts } from './step-facts';
import { StepSpan } from './step-span';
import { INSET, NOTE, SECTION, SECTION_TITLE } from './styles';

const ROLE: Record<TraceMessage['role'], string> = {
  system: 'System',
  user: 'User',
  assistant: 'Assistant',
  tool: 'Tool',
};

/** Token count and mean logprob, when the trace recorded them. */
function tokenNote({ token_ids, logprobs }: TraceMessage): string | null {
  if (!token_ids) return null;
  const count = plural(token_ids.length, 'token');
  if (!logprobs?.length) return count;
  return `${count}, mean logprob ${(logprobs.reduce((sum, value) => sum + value, 0) / logprobs.length).toFixed(3)}`;
}

/**
 * The first action of `step`'s reply when `step` is a later one, else null. A reply's messages,
 * tokens and cost are recorded on its first action only, so a later action points there.
 */
function replyStepOf(trace: Trace, step: TraceStep): TraceStep | null {
  const first = trace.turns.find((turn) => turn.includes(step.index))?.[0];
  return first === undefined || first === step.index ? null : trace.steps[first - 1];
}

interface SectionProps {
  title: string;
  /** The whole field as text, for its Copy button; left out when there is nothing to copy. */
  copy?: string;
  children: ReactNode;
}

/** A titled field of the Step tab, with a button that copies it whole. */
export function Section({ title, copy, children }: SectionProps) {
  return (
    <section aria-label={title} className={SECTION}>
      <header className="flex min-h-6 items-center justify-between gap-2">
        <h2 className={SECTION_TITLE}>{title}</h2>
        {copy !== undefined && (
          // Keyed by its text: another step's field gets a fresh button, not one still named "Copied".
          <CopyButton key={copy} text={copy} label={`Copy ${title.toLowerCase()}`} />
        )}
      </header>
      {children}
    </section>
  );
}

/**
 * How a step ended, when not cleanly: why it failed, as an error to copy, or, in the neutral tone,
 * how its command exited, since the command ran, or that the sandbox blocked its web lookup
 * (`turnNeutralEnding`). Nothing for a step that went through.
 */
export function EndingSection({ failure, exit }: { failure: string | null; exit: string | null }) {
  if (failure) {
    return (
      <Section title="Error" copy={failure}>
        <Notice tone="error">
          <span className="font-mono whitespace-pre-wrap">{failure}</span>
        </Notice>
      </Section>
    );
  }
  if (!exit) return null;
  return (
    <Notice tone="neutral">
      <span className="font-mono whitespace-pre-wrap">{exit}</span>
    </Notice>
  );
}

/** A message as the Messages section shows and copies it. */
interface Said {
  text: string;
  /** A reply's thinking, folded above its text; '' for none. */
  thinking: string;
  /** What stands in place of the text of a reply that wrote none and called tools; null otherwise. */
  note: string | null;
}

/** A message as the Messages section shows and copies it: a model's reply read by `readReply`. */
function said({ role, content }: TraceMessage): Said {
  if (role !== 'assistant') return { text: content, thinking: '', note: null };
  const { text, thinking, calls } = readReply(content);
  return { text, thinking, note: !text && calls.length ? `No text: it called ${calls.join(', ')}.` : null };
}

/**
 * The messages new at the step, each under its role, a reply's thinking folded above its text,
 * and the tools it called when it wrote none; a later action of a reply says where they are.
 */
function StepMessages({ step, replyStep }: { step: TraceStep; replyStep: TraceStep | null }) {
  const { messages } = step;
  const copied = (message: TraceMessage) => {
    const { text, note } = said(message);
    return `${message.role}: ${note ?? text}`;
  };
  return (
    <Section title="Messages" copy={messages.length ? messages.map(copied).join('\n\n') : undefined}>
      {messages.length === 0 && (
        <p className={NOTE}>
          {replyStep
            ? `This action came from the reply on step ${replyStep.index}.`
            : 'No messages recorded for this step.'}
        </p>
      )}
      {messages.map((message, index) => {
        const tokens = tokenNote(message);
        const { text, thinking, note } = said(message);
        return (
          <article key={index} aria-label={`${ROLE[message.role]} message`} className={INSET}>
            <header className="mb-1 flex flex-wrap items-baseline justify-between gap-x-2 text-caption-1-medium text-text-tertiary">
              <span>{ROLE[message.role]}</span>
              {tokens && <span>{tokens}</span>}
            </header>
            {thinking && (
              <MoreLines
                text={thinking}
                summary={`Thinking, ${plural(thinking.split('\n').length, 'line')}`}
                className="mb-1 text-body-2-regular text-text-secondary"
              />
            )}
            {note ? (
              <p className={NOTE}>{note}</p>
            ) : (
              <ExpandableText text={text} mono={message.role === 'tool'} name="message" />
            )}
          </article>
        );
      })}
    </Section>
  );
}

/** What the step did: the action's name, the file it wrote to, and its arguments in full. */
function StepAction({ action }: { action: TraceStep['action'] }) {
  const name = actionName(action);
  const args = actionArgs(action);
  const argsText =
    args === undefined ? undefined : typeof args === 'string' ? args : JSON.stringify(args, null, 2);
  return (
    <Section title="Action" copy={argsText ?? name}>
      <div className={INSET}>
        <p className="font-mono text-body-2-medium text-text-primary">
          {name}
          {action.action_type === 'write_file' && action.path && (
            <span className="text-body-2-regular text-text-secondary"> {action.path}</span>
          )}
        </p>
        {argsText !== undefined && <ExpandableText text={argsText} mono name="arguments" className="mt-1" />}
      </div>
    </Section>
  );
}

/** What came back from the action, or that nothing did. */
function StepObservation({ observation }: { observation: Observation | null }) {
  return (
    <Section title="Observation" copy={observation?.content || undefined}>
      {observation ? (
        <div className={INSET}>
          <ExpandableText text={observation.content} mono name="observation" />
        </div>
      ) : (
        <p className={NOTE}>No observation: the step failed before producing one</p>
      )}
      {observation?.screenshot && <p className={NOTE}>Its screenshot is on the Screen tab.</p>}
      {observation?.done && <p className={NOTE}>This observation ended the episode.</p>}
    </Section>
  );
}

/**
 * The step as the trace holds it, with what only the provider can read left out (`shownJson`).
 * Folded: the sections above it already show every field. It is drawn only while it is open: a code
 * block measures itself, so the browser lays out even a closed one. A long one opens in pages.
 */
function StepRawJson({ step }: { step: TraceStep }) {
  const [open, setOpen] = useState(false);
  const raw = shownJson(step, 2);
  const title = `step ${step.index}`;
  const block = { key: title, title, text: raw };
  return (
    <details onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary
        className={cx(
          'w-fit cursor-pointer rounded-md',
          SECTION_TITLE,
          'outline-none focus-visible:ring-2 focus-visible:ring-border-focus-ring',
        )}
      >
        Raw JSON, {plural(raw.split('\n').length, 'line')}
      </summary>
      {open && (
        // The gap is on a wrapper: the block resets its own margin.
        <div className="mt-2">
          {isLongLog([block]) ? (
            <LongLog sections={[block]} name="raw-json" />
          ) : (
            <CodeBlock code={raw} language="json" filename={title} wrap />
          )}
        </div>
      )}
    </details>
  );
}

/**
 * The selected step in full: what kind of action it was, where its measured time sits in the
 * episode, its model, tokens and cost, then its error, messages, action, observation and raw
 * JSON, each copied whole by its own button. Long text folds but nothing is cut.
 */
export function StepTab({ detail, selected }: { detail: TraceDetail; selected: number }) {
  const { trace } = detail;
  const step = trace.steps[selected];
  if (!step) {
    // No end event: the episode may only not have acted yet, so nothing is said to have gone wrong.
    return detail.finished_at === null ? (
      <EmptyState title="No step to show yet">Steps appear here as the episode acts.</EmptyState>
    ) : (
      <EmptyState title="No step to show">
        This trace recorded no actions. Open the Logs tab to see why.
      </EmptyState>
    );
  }
  const kind = actionKind(step.action);
  const replyStep = replyStepOf(trace, step);
  const details = step.step_verifier?.details;
  return (
    <div className="flex flex-col gap-4">
      <header className="flex min-w-0 items-center gap-2">
        {kind && <Badge>{ACTION_KINDS[kind]}</Badge>}
        <h2 className={cx('min-w-0 truncate', SECTION_TITLE)}>
          Step {step.index}, <span className="font-mono">{actionName(step.action)}</span>
        </h2>
      </header>
      <StepSpan trace={trace} selected={selected} />
      <StepFacts trace={trace} step={step} replyStep={replyStep} />
      {typeof details === 'string' && details && (
        <p className={NOTE}>
          <span className="text-text-tertiary">Step verifier: </span>
          {details}
        </p>
      )}
      <EndingSection failure={stepFailure(step)} exit={stepExit(step)} />
      <StepMessages step={step} replyStep={replyStep} />
      <StepAction action={step.action} />
      <StepObservation observation={step.observation} />
      <StepRawJson step={step} />
    </div>
  );
}
