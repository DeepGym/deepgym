import Link from 'next/link';

interface AllLinkProps {
  /** The page that lists every row. */
  href: string;
  /** What the rows are, in the plural: "traces". */
  noun: string;
  /** How many rows the card lists. */
  listed: number;
  /** How many rows there are; undefined until that is known. */
  total: number | undefined;
}

/**
 * The link in a summary card's header to the page with every row. A card that lists only some of
 * them says how many of how many beside the link, so a short list never passes for the whole.
 */
export function AllLink({ href, noun, listed, total }: AllLinkProps) {
  return (
    <span className="flex items-center gap-2 whitespace-nowrap">
      {total !== undefined && total > listed && (
        <span className="text-caption-1-regular text-text-tertiary tabular-nums">
          {listed} of {total}
        </span>
      )}
      <Link
        href={href}
        className="rounded-sm text-caption-1-medium text-accent outline-none hover:underline focus-visible:ring-2 focus-visible:ring-border-focus-ring"
      >
        All {noun}
      </Link>
    </span>
  );
}
