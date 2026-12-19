'use client';

import type { ReactNode } from 'react';
import { Button } from '@/components/affect/button-clean';
import { SegmentedControl } from '@/components/affect/segmented-control-clean';
import { Tooltip } from '@/components/affect/tooltip-clean';
import { ACTION_KINDS, actionKind } from '@/components/replay/describe-action';
import { PlayControls } from '@/components/replay/play-controls';
import { ChoiceChips } from '@/components/ui/choice-chips';
import { EmptyState } from '@/components/ui/empty-state';
import {
  finalAnswer,
  listedExits,
  listedFailures,
  nextFailedStep,
  stepReplies,
  stepShots,
} from '@/lib/trace';
import { TURN_KINDS, turnKind, turnTitles } from '@/lib/turns';
import type { TraceDetail } from '@/lib/types';
import { useHotkey } from '@/lib/use-hotkey';
import type { Stepper } from '@/lib/use-stepper';
import { cx } from '@/utils/cx';
import { ExpandableText } from './expandable-text';
import { rowKeys } from './picked-row';
import { FOCUS } from './step-button';
import { StepGrid } from './step-grid';
import { ALL_KINDS, kindFilter } from './step-kinds';
import { StepRow } from './step-row';
import { NOTE, SECTION, SECTION_TITLE } from './styles';
import { TraceOutcome } from './trace-verdict';
import { TurnRow } from './turn-row';
import { useStepScroll } from './use-step-scroll';

/** How the steps are laid out: one under another with their words, or all at once as their screens. */
export const STEPS_VIEWS = ['list', 'grid'] as const;
export type StepsView = (typeof STEPS_VIEWS)[number];

interface NextFailedButtonProps {
  /** The positions of the steps that failed, in order. */
  failed: number[];
  stepper: Stepper;
}

/** A button that jumps to the next failed step; e and shift+e jump forward and back. */
function NextFailedButton({ failed, stepper }: NextFailedButtonProps) {
  const count = failed.length;
  const jump = (direction: 1 | -1) => {
    const next = nextFailedStep(failed, stepper.index, direction);
    if (next !== null) stepper.select(next);
  };
  useHotkey('e', () => jump(1), count > 0);
  useHotkey('E', () => jump(-1), count > 0);
  if (count === 0) return null;
  return (
    <Tooltip content="Next failed step, shift for the previous" shortcut="E">
      {/* Words alone: the failed step's own row carries the status mark. */}
      <Button variant="secondary" aria-label={`Next failed step, ${count} failed`} onClick={() => jump(1)}>
        Next failed
      </Button>
    </Tooltip>
  );
}

/**
 * The verdict, pinned under the steps, where the episode ends. Without a verdict the badge stands
 * alone: no score, never a 0. The reason is the page header's to give, once.
 */
function VerdictRow({ detail, onShowGrade }: { detail: TraceDetail; onShowGrade: () => void }) {
  return (
    <button
      type="button"
      onClick={onShowGrade}
      className={cx(
        FOCUS,
        'group flex w-full shrink-0 cursor-pointer flex-wrap items-center gap-x-2 gap-y-1 border-t border-separator-border px-4 py-2 text-start hover:bg-background-secondary-hover motion-safe:transition-colors',
      )}
    >
      <span className="text-caption-1-medium text-text-tertiary">Verdict</span>
      <TraceOutcome detail={detail} />
      <span className="ms-auto text-caption-1-medium text-accent underline-offset-2 group-hover:underline">
        Open grade
      </span>
    </button>
  );
}

/** What the agent said when it stopped acting (`finalAnswer`), after its last step. */
function FinalAnswer({ text }: { text: string }) {
  return (
    <section aria-label="Final answer" className={cx(SECTION, 'border-t border-separator-border px-4 py-2')}>
      <h2 className={SECTION_TITLE}>Final answer</h2>
      <ExpandableText text={text} />
    </section>
  );
}

/** The box the steps scroll in. The selected step is kept in view there, and holds the focus. */
function Scroller({ stepIndex, children }: { stepIndex: number | undefined; children: ReactNode }) {
  return (
    <div
      ref={useStepScroll<HTMLDivElement>(stepIndex, 'down')}
      className="scrollbar-thin min-h-0 flex-1 overflow-y-auto border-t border-separator-border"
    >
      {children}
    </div>
  );
}

interface StepListProps {
  detail: TraceDetail;
  /** The page's stepper; its index is the 0-based position of the selected step. */
  stepper: Stepper;
  /** Called by the pinned verdict row. */
  onShowGrade: () => void;
  /** The kind of step picked out, as the page keeps it; null, or a kind this episode lacks, is all of them. */
  kind: string | null;
  onKindChange: (kind: string | null) => void;
  /** The layout, as the page keeps it. A trace with no screenshots is a list whatever this says. */
  view: StepsView;
  onViewChange: (view: StepsView) => void;
  /**
   * Whether the inspector beside the list shows the selected step, what came back from it included:
   * then the step's row leaves that out.
   */
  stepBeside: boolean;
  /** Height classes from the page: the steps scroll inside whatever height they leave them. */
  className?: string;
}

/**
 * The episode a step at a time, in the order the agent acted. As a list, each step is a row: what
 * it did in plain words, the model's message that led to it, and the screen it left; the selected
 * step is open (`StepRow`). A CLI run's steps are its turns (`cli_turns`): each message, thought
 * and tool call, and the final reply last (`TurnRow`). As a grid, a trace with screenshots is a
 * sheet of every screen (`StepGrid`). Picking a kind dims the steps of every other kind and
 * selects the first step of the kind, unless the selected step is of it already. Only the steps
 * scroll: the controls above them and the verdict under them stay put. The steps are one tab stop:
 * the up and down arrows, Home and End move along them. It draws no surface of its own: the page
 * puts it in a pane or a card.
 */
export function StepList({
  detail,
  stepper,
  onShowGrade,
  kind,
  onKindChange,
  view,
  onViewChange,
  stepBeside,
  className,
}: StepListProps) {
  const { steps } = detail.trace;
  const turns = detail.cli_turns;
  const count = turns ? turns.length : steps.length;
  const failedAt = listedFailures(detail);
  const ended = { failed: new Set(failedAt), exit: new Set(listedExits(detail)) };
  const { choices, picked, dimmed, positionsOf } = turns
    ? kindFilter(turns.map(turnKind), TURN_KINDS, ended, kind)
    : kindFilter(
        steps.map((step) => actionKind(step.action)),
        ACTION_KINDS,
        ended,
        kind,
      );
  const pickKind = (value: string) => {
    onKindChange(value === ALL_KINDS ? null : value);
    if (value === ALL_KINDS) return;
    // The selection goes with the pick, to the first step of the kind: left on a step the kind
    // dims, the inspector would hold open a step the list points away from. A step of the kind
    // stays selected, and a dimmed one can still be selected after.
    const ofKind = positionsOf(value);
    if (!ofKind.includes(stepper.index)) stepper.select(ofKind[0]);
  };
  const shots = stepShots(detail.trace);
  const hasShots = shots.some(Boolean);
  const grid = hasShots && view === 'grid';
  const replies = stepReplies(detail.trace);
  // A CLI run's final reply is its last turn.
  const answer = turns ? null : finalAnswer(detail.trace);
  // A run that recorded no model message says so once, above its steps, and not on each of them.
  // A CLI run's messages are turns of their own.
  const hasReplies = Boolean(turns) || replies.some((reply) => reply !== null);
  const keys = rowKeys(count, stepper.index, stepper.select);

  return (
    <section aria-label="Steps" className={cx('flex min-h-0 min-w-0 flex-col', className)}>
      {count === 0 ? (
        <div className="px-4">
          {detail.finished_at === null ? (
            <EmptyState title="No steps recorded yet">They appear here as the episode acts.</EmptyState>
          ) : (
            <EmptyState title="No steps recorded">Open the Logs tab to see why the episode ended.</EmptyState>
          )}
          {answer && <FinalAnswer text={answer} />}
        </div>
      ) : (
        <>
          {/* The gap between the groups is twice the gap inside one. */}
          <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-2 px-4 py-2">
            <span className="flex items-center gap-2">
              <PlayControls stepper={stepper} />
              <span className="text-caption-1-medium text-text-secondary tabular-nums">
                Step {stepper.index + 1} of {count}
              </span>
            </span>
            <NextFailedButton failed={failedAt} stepper={stepper} />
            {(choices.length > 1 || hasShots) && (
              <span className="ms-auto flex min-w-0 flex-wrap items-center gap-2">
                {/* Up to eight kinds with their counts: they wrap, so none is out of sight at any width. */}
                {choices.length > 1 && (
                  <ChoiceChips
                    label="Kind of step to pick out"
                    options={[{ value: ALL_KINDS, label: 'All' }, ...choices]}
                    value={picked}
                    onChange={pickKind}
                  />
                )}
                {hasShots && (
                  <SegmentedControl<StepsView>
                    aria-label="Lay the steps out as"
                    variant="buttons"
                    size="sm"
                    options={[
                      { value: 'list', label: 'List' },
                      { value: 'grid', label: 'Grid' },
                    ]}
                    value={grid ? 'grid' : 'list'}
                    onChange={onViewChange}
                  />
                )}
              </span>
            )}
          </div>
          {!hasReplies && !answer && (
            <p className={cx(NOTE, 'shrink-0 px-4 pb-2')}>
              This run recorded no model messages, so the steps show what the agent did, not why.
            </p>
          )}
          {/* A box of its own for each layout: the selected step is brought into view where that layout has it. */}
          <Scroller
            key={grid ? 'grid' : 'list'}
            stepIndex={turns ? stepper.index + 1 : steps[stepper.index]?.index}
          >
            {turns ? (
              <ol className="py-1" onKeyDown={keys}>
                {turnTitles(turns).map((title, position) => (
                  <TurnRow
                    // A turn has no id: its place in the run is what it is.
                    key={position}
                    turn={turns[position]}
                    title={title}
                    number={position + 1}
                    selected={position === stepper.index}
                    dimmed={dimmed.has(position)}
                    withOutput={!stepBeside}
                    onSelect={() => stepper.select(position)}
                  />
                ))}
              </ol>
            ) : grid ? (
              <StepGrid
                steps={steps}
                shots={shots}
                dimmed={dimmed}
                selected={stepper.index}
                onSelect={stepper.select}
                onKeyDown={keys}
              />
            ) : (
              <ol className="py-1" onKeyDown={keys}>
                {steps.map((step, position) => (
                  <StepRow
                    key={step.index}
                    step={step}
                    reply={replies[position]}
                    runHasReplies={hasReplies}
                    shot={shots[position]}
                    selected={position === stepper.index}
                    dimmed={dimmed.has(position)}
                    withOutput={!stepBeside}
                    onSelect={() => stepper.select(position)}
                  />
                ))}
              </ol>
            )}
            {answer && <FinalAnswer text={answer} />}
          </Scroller>
        </>
      )}
      <VerdictRow detail={detail} onShowGrade={onShowGrade} />
    </section>
  );
}
