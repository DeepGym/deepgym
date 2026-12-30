'use client';

import { RiDownloadLine } from '@remixicon/react';
import { IconButton } from '@/components/affect/icon-button-clean';
import { downloadText } from '@/lib/download';

interface DownloadButtonProps {
  /** Makes the text, once it is asked for. */
  text: () => string;
  /** The name of the file. */
  file: string;
  /** Accessible name and tooltip, e.g. "Download all lines". */
  label: string;
}

/** Icon button that hands the reader a text as a file. */
export function DownloadButton({ text, file, label }: DownloadButtonProps) {
  return (
    <IconButton
      size="sm"
      icon={<RiDownloadLine />}
      label={label}
      onClick={() => downloadText(file, text())}
    />
  );
}
