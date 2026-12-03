import { timeAgo } from '@/lib/format';

interface TimeAgoProps {
  /** The moment, as the server sent it. */
  at: string;
  className?: string;
}

/** How long ago something happened; the moment itself is in the tooltip. */
export function TimeAgo({ at, className }: TimeAgoProps) {
  return (
    <time dateTime={at} title={at} className={className}>
      {timeAgo(at)}
    </time>
  );
}
