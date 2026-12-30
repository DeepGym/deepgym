'use client';

import { RiCheckLine, RiFileCopyLine } from '@remixicon/react';
import { useState } from 'react';
import { IconButton } from '@/components/affect/icon-button-clean';

interface CopyButtonProps {
  /** The text, or what makes it once it is asked for. */
  text: string | (() => string);
  /** Accessible name and tooltip, e.g. "Copy code" or "Copy trace id". */
  label: string;
  /** Layout only. */
  className?: string;
}

/** How long a copy says it worked. */
export const COPIED_MS = 1500;

/** Icon button that copies `text` and shows a check for a moment. */
export function CopyButton({ text, label, className }: CopyButtonProps) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    await navigator.clipboard.writeText(typeof text === 'string' ? text : text());
    setCopied(true);
    setTimeout(() => setCopied(false), COPIED_MS);
  };
  return (
    <IconButton
      size="sm"
      className={className}
      icon={copied ? <RiCheckLine /> : <RiFileCopyLine />}
      label={copied ? 'Copied' : label}
      onClick={copy}
    />
  );
}
