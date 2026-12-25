'use client';

import { useEffect, useRef, useState } from 'react';
import { Tooltip } from '@/components/affect/tooltip-clean';
import { checkWords, countedErrorWords, errorWords, useGlossary } from '@/lib/glossary';
import { cx } from '@/utils/cx';
import { RowControl } from './data-table';

/** Marks a name that explains itself, in the name's own color, and rings it under keyboard focus. */
const TRIGGER =
  'cursor-help rounded-sm text-start underline decoration-text-tertiary decoration-dotted underline-offset-2 outline-none focus-visible:ring-2 focus-visible:ring-border-focus-ring';

interface ExplainedNameProps {
  /** The name as the record carries it, shown as it is: logs, the CLI and reports use it. */
  name: string;
  /** What it means (`lib/glossary`); none for a name without words, or inside a link. */
  words: string | undefined;
  /** Cut with an ellipsis where it does not fit; hover then shows the whole name, with or without words. */
  cut?: boolean;
  className?: string;
}

/**
 * A name a record carries, such as an error type or a QA check, in mono, with what it means in a
 * tooltip. Hover, keyboard focus and a press open it. The tooltip leaves a tap out, so a press opens
 * it here and a press anywhere else closes it. Pressing it never runs the action of the row it is
 * in. A name without words is the name alone: inside a link, where no control may go, pass none.
 */
export function ExplainedName({ name, words, cut = false, className }: ExplainedNameProps) {
  const [open, setOpen] = useState(false);
  const trigger = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    // In the capture phase: a control that keeps its events from its row still closes it.
    const close = (event: PointerEvent) => {
      if (!(event.target instanceof Node && trigger.current?.contains(event.target))) setOpen(false);
    };
    document.addEventListener('pointerdown', close, true);
    return () => document.removeEventListener('pointerdown', close, true);
  }, [open]);

  const shown = cx('font-mono', cut && 'min-w-0 truncate', className);
  if (!words) {
    return (
      <span title={cut ? name : undefined} className={shown}>
        {name}
      </span>
    );
  }
  return (
    <RowControl className={cx(cut && 'max-w-full min-w-0')}>
      <Tooltip content={`${name}: ${words}`} open={open} onOpenChange={setOpen}>
        <button
          ref={trigger}
          type="button"
          // The one tooltip: a line the name stands in may have a title, which would open over it.
          title=""
          className={cx(shown, TRIGGER)}
          // The tooltip closes on a press; this one opens on it, which is how a touch screen reaches it.
          onClick={(event) => {
            event.preventDefault();
            setOpen(true);
          }}
        >
          {name}
        </button>
      </Tooltip>
    </RowControl>
  );
}

/** How a name shows, whatever it explains. */
interface Shown extends Pick<ExplainedNameProps, 'cut' | 'className'> {
  /** Inside a link, where no control may go: the name alone. */
  inLink?: boolean;
}

interface ErrorTypeNameProps extends Shown {
  errorType: string;
  /**
   * The record's own, which picks its words (`errorWords`): null while that is not known. For a
   * count of records with a verdict and without, `'counted'`: both meanings (`countedErrorWords`).
   */
  hasVerdict: boolean | null | 'counted';
}

/**
 * The error type a record ended with, explained for a record with its verdict or without one, or
 * for a count of both.
 */
export function ErrorTypeName({ errorType, hasVerdict, inLink = false, ...shown }: ErrorTypeNameProps) {
  const glossary = useGlossary();
  const words = inLink
    ? undefined
    : hasVerdict === 'counted'
      ? countedErrorWords(glossary, errorType)
      : errorWords(glossary, errorType, hasVerdict);
  return <ExplainedName name={errorType} words={words} {...shown} />;
}

/** A QA check's name, with what it checks. */
export function CheckName({ name, inLink = false, ...shown }: Shown & { name: string }) {
  const glossary = useGlossary();
  const words = inLink ? undefined : checkWords(glossary, name);
  return <ExplainedName name={name} words={words} {...shown} />;
}
