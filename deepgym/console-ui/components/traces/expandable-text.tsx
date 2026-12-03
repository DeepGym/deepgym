'use client';

import { useState } from 'react';
import { formatCount, plural } from '@/lib/format';
import { cx } from '@/utils/cx';

/** Text longer than this many lines or characters starts folded to COLLAPSED_LINES lines. */
const COLLAPSED_LINES = 12;
const COLLAPSED_CHARS = 1500;

interface ExpandableTextProps {
  text: string;
  /** Monospace, for tool output and logs. */
  mono?: boolean;
  className?: string;
}

/** Wrapped plain text; long text is folded with a button that shows all of it (nothing is cut). */
export function ExpandableText({ text, mono, className }: ExpandableTextProps) {
  const [open, setOpen] = useState(false);
  if (!text) return <p className="text-body-2-regular text-text-tertiary italic">(empty)</p>;
  const lines = text.split('\n').length;
  const long = lines > COLLAPSED_LINES || text.length > COLLAPSED_CHARS;
  return (
    <div className={className}>
      <p
        className={cx(
          'break-words whitespace-pre-wrap text-text-primary',
          mono ? 'font-mono text-body-2-regular' : 'text-body-2-regular',
          long && !open && 'line-clamp-12',
        )}
      >
        {text}
      </p>
      {long && (
        <button
          type="button"
          aria-expanded={open}
          onClick={() => setOpen((value) => !value)}
          className="mt-1 cursor-pointer rounded-lg text-caption-1-medium text-text-secondary underline-offset-2 outline-none hover:text-text-primary hover:underline focus-visible:ring-2 focus-visible:ring-border-focus-ring"
        >
          {open
            ? 'Show less'
            : lines > COLLAPSED_LINES
              ? `Show all ${plural(lines, 'line')}`
              : `Show all ${formatCount(text.length)} characters`}
        </button>
      )}
    </div>
  );
}
