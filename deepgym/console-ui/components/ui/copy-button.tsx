'use client';

import { RiCheckLine, RiFileCopyLine } from '@remixicon/react';
import { useState } from 'react';
import { cx } from '@/utils/cx';

interface CopyButtonProps {
  text: string;
  /** Accessible name, e.g. "Copy code" or "Copy trace id". */
  label: string;
  className?: string;
}

/** Small "Copy" button that copies `text` and says "Copied" for a moment. */
export function CopyButton({ text, label, className }: CopyButtonProps) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    await navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };
  return (
    <button
      type="button"
      onClick={copy}
      aria-label={label}
      className={cx(
        'flex h-6 cursor-pointer items-center gap-1 rounded-lg px-1.5 text-caption-1-medium outline-none transition-colors hover:bg-background-secondary-hover focus-visible:ring-2 focus-visible:ring-border-focus-ring',
        copied ? 'text-status-lime-text' : 'text-text-tertiary hover:text-text-primary',
        className,
      )}
    >
      {copied ? (
        <RiCheckLine aria-hidden className="size-3.5" />
      ) : (
        <RiFileCopyLine aria-hidden className="size-3.5" />
      )}
      {copied ? 'Copied' : 'Copy'}
    </button>
  );
}
