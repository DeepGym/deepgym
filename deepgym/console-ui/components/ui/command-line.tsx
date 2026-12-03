import { CopyButton } from '@/components/ui/copy-button';

/** A command's arguments and the spaces between them, in order. Double quotes keep an argument whole. */
const PIECES = /(?:"[^"]*"|\S)+|\s+/g;

/** One shell command on a quiet line, with a button that copies it. */
export function CommandLine({ text }: { text: string }) {
  return (
    <div className="flex min-h-8 items-center gap-1 rounded-md bg-background-secondary-default py-1 ps-3 pe-1">
      <code className="min-w-0 flex-1 font-mono text-caption-1-regular break-words text-text-primary">
        {text.match(PIECES)?.map((piece, index) =>
          piece.trim() ? (
            // An argument is one box, so a long command wraps between two arguments and never
            // after the hyphens of a flag. One longer than the line still breaks, inside its box.
            <span key={index} className="inline-block max-w-full">
              {piece}
            </span>
          ) : (
            piece
          ),
        )}
      </code>
      <CopyButton text={text} label="Copy command" />
    </div>
  );
}
