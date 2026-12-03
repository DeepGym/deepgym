import type { ReactNode } from 'react';
import { cx } from '@/utils/cx';

/** The focus ring of a row: inside its edge, so the rows above and below do not cut it. */
export const FOCUS =
  'outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-border-focus-ring';

/**
 * The look of the selected step: the selected-row fill with the accent mark at its start, as the
 * row that is open beside a table has them. The fill alone is a shade from the hover's, and a
 * step under the pointer was taken for the selected one.
 */
export const SELECTED = 'bg-background-tertiary-default shadow-[inset_2px_0_0_var(--color-accent)]';

/** A step's number, as every list of steps writes it. */
export function StepNumber({ index, selected }: { index: number; selected: boolean }) {
  return (
    <span
      className={cx(
        'text-caption-1-medium tabular-nums',
        selected ? 'text-text-primary' : 'text-text-tertiary',
      )}
    >
      {index}
    </span>
  );
}

interface StepButtonProps {
  /** The step's 1-based index: what the button is found by. */
  index: number;
  /** What a screen reader hears for the step. */
  label: string;
  /** The id of text that says more of the step than its label does, such as the model's message. */
  describedBy?: string;
  selected: boolean;
  onSelect: () => void;
  /** The button's own layout. */
  className: string;
  children: ReactNode;
}

/**
 * A step to pick, as a row of a list or a cell of a grid. The steps of one list are one tab stop,
 * the selected one; the list's keys (`rowKeys`) and the stepper's move it from there.
 */
export function StepButton({
  index,
  label,
  describedBy,
  selected,
  onSelect,
  className,
  children,
}: StepButtonProps) {
  return (
    <button
      type="button"
      data-step={index}
      tabIndex={selected ? 0 : -1}
      aria-current={selected ? 'step' : undefined}
      aria-label={label}
      aria-describedby={describedBy}
      onClick={onSelect}
      className={cx(
        FOCUS,
        'w-full cursor-pointer text-start motion-safe:transition-colors',
        selected ? SELECTED : 'hover:bg-background-secondary-hover',
        className,
      )}
    >
      {children}
    </button>
  );
}
