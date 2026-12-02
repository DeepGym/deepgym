'use client';

import { RiCheckLine, RiFileCopyLine } from '@remixicon/react';
import { useState } from 'react';
import { IconButton } from '@/components/affect/icon-button-clean';

interface CopyButtonProps {
  text: string;
  /** Accessible name and tooltip, e.g. "Copy code" or "Copy trace id". */
  label: string;
  /** Layout only. */
  className?: string;
}

/** Icon button that copies `text` and shows a check for a moment. */
export function CopyButton({ text, label, className }: CopyButtonProps) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    await navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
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
