'use client';

import { useMemo, useState } from 'react';
import { hiddenOnPage } from '@/lib/account';
import { formatCount, plural } from '@/lib/format';
import { isLongLog } from '@/lib/log-pages';
import { cx } from '@/utils/cx';
import { LogText } from './long-log';

/** Text longer than this many lines or characters starts folded to COLLAPSED_LINES lines. */
const COLLAPSED_LINES = 12;
const COLLAPSED_CHARS = 1500;
/** The most of a folded text that is on the page: 12 lines of over 1,600 characters. The rest would only take memory. */
const FOLDED_CHARS = 20_000;

interface ExpandableTextProps {
  text: string;
  /** Monospace, for tool output and logs. */
  mono?: boolean;
  /** What the text is: the name of its block, its pager and its download once it is in pages. */
  name?: string;
  className?: string;
}

/**
 * Wrapped plain text; long text is folded with a button that shows all of it (nothing is cut). A text
 * too long to be on the page whole (`isLongLog`) then opens in pages, as in the Logs tab.
 */
export function ExpandableText({ text, mono, name = 'text', className }: ExpandableTextProps) {
  const [open, setOpen] = useState(false);
  // The account is hidden before the cut, which could go through a home folder.
  const shown = useMemo(
    () => (open || text.length <= FOLDED_CHARS ? text : hiddenOnPage(text).slice(0, FOLDED_CHARS)),
    [open, text],
  );
  if (!text) return <p className="text-body-2-regular text-text-tertiary italic">(empty)</p>;
  const lines = text.split('\n').length;
  const long = lines > COLLAPSED_LINES || text.length > COLLAPSED_CHARS;
  return (
    <div className={className}>
      {open && isLongLog([{ text }]) ? (
        // Another text in its place, as that of the next step, opens at its own end.
        <LogText
          key={text}
          section={{ key: name, title: name, text }}
          file={`${name.replaceAll(' ', '-')}.log`}
        />
      ) : (
        <p
          className={cx(
            'break-words whitespace-pre-wrap text-text-primary',
            mono ? 'font-mono text-body-2-regular' : 'text-body-2-regular',
            long && !open && 'line-clamp-12',
          )}
        >
          {shown}
        </p>
      )}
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
