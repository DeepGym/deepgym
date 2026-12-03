import { plural } from '@/lib/format';
import { cx } from '@/utils/cx';

interface MoreLinesProps {
  /** The lines after the first one, which the reader already sees. */
  text: string;
  /** Monospace, for what a program printed. */
  mono?: boolean;
  className?: string;
}

/**
 * The rest of a text after its first line, folded behind a summary that counts its lines, with
 * its line breaks kept. A plain summary keeps the browser's own marker, as the task in the page
 * header does.
 */
export function MoreLines({ text, mono, className }: MoreLinesProps) {
  return (
    <details className={className}>
      <summary className="cursor-pointer rounded-md text-caption-1-medium outline-none focus-visible:ring-2 focus-visible:ring-border-focus-ring">
        {plural(text.split('\n').length, 'more line')}
      </summary>
      <p className={cx('mt-1 break-words whitespace-pre-wrap', mono && 'font-mono')}>{text}</p>
    </details>
  );
}
