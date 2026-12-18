import { Markdown } from '@/components/ui/markdown';
import { plural } from '@/lib/format';
import { cx } from '@/utils/cx';

interface MoreLinesProps {
  /** The folded text: the lines after a first one the reader already sees, or a whole text `summary` names. */
  text: string;
  /** What the summary says; by default how many lines are folded, as "3 more lines". */
  summary?: string;
  /** Monospace, for what a program printed. */
  mono?: boolean;
  /** Markdown, for what a model wrote to be read: shown as prose (`Markdown`). */
  markdown?: boolean;
  className?: string;
}

/**
 * Text folded behind a summary, with its line breaks kept, or as prose when it is Markdown. A plain
 * summary keeps the browser's own marker, as the task in the page header does.
 */
export function MoreLines({
  text,
  summary = plural(text.split('\n').length, 'more line'),
  mono,
  markdown,
  className,
}: MoreLinesProps) {
  return (
    <details className={className}>
      <summary className="cursor-pointer rounded-md text-caption-1-medium outline-none focus-visible:ring-2 focus-visible:ring-border-focus-ring">
        {summary}
      </summary>
      {markdown ? (
        <Markdown source={text} className="mt-1" />
      ) : (
        <p className={cx('mt-1 break-words whitespace-pre-wrap', mono && 'font-mono')}>{text}</p>
      )}
    </details>
  );
}
