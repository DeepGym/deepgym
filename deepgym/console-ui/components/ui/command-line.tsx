import { CopyButton } from '@/components/ui/copy-button';

/** One shell command on a quiet line, with a button that copies it. */
export function CommandLine({ text }: { text: string }) {
  return (
    <div className="flex min-h-8 items-center gap-1 rounded-md bg-background-secondary-default py-1 ps-3 pe-1">
      <code className="min-w-0 flex-1 font-mono text-caption-1-regular break-words text-text-primary">
        {text}
      </code>
      <CopyButton text={text} label="Copy command" />
    </div>
  );
}
