'use client';

import { RiDownloadLine, RiFileCopyLine } from '@remixicon/react';
import { useState } from 'react';
import { Button } from '@/components/affect/button-clean';
import { COPIED_MS } from '@/components/ui/copy-button';
import { errorText } from '@/lib/api';
import type { JobDetail } from '@/lib/types';

/**
 * Copy the job, every run included, as JSON, or download it as job-<id>.json. On a phone the two
 * buttons keep their icons and their names for a screen reader, so the bar's actions fit one row.
 * "Copied" goes after a moment; a copy that failed keeps its reason until the next try.
 */
export function JobExport({ job }: { job: JobDetail }) {
  const [note, setNote] = useState<string>();
  const json = () => JSON.stringify(job, null, 2);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(json());
      setNote('Copied');
      setTimeout(() => setNote((shown) => (shown === 'Copied' ? undefined : shown)), COPIED_MS);
    } catch (caught) {
      setNote(`Could not copy: ${errorText(caught)}`);
    }
  };
  const download = () => {
    const url = URL.createObjectURL(new Blob([json()], { type: 'application/json' }));
    const link = Object.assign(document.createElement('a'), { href: url, download: `job-${job.id}.json` });
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <>
      <Button variant="secondary" size="sm" icon={<RiFileCopyLine />} onClick={copy}>
        <span className="max-sm:sr-only">Copy JSON</span>
      </Button>
      <Button variant="secondary" size="sm" icon={<RiDownloadLine />} onClick={download}>
        <span className="max-sm:sr-only">Download JSON</span>
      </Button>
      {note && (
        <span role="status" className="text-caption-1-medium text-text-secondary">
          {note}
        </span>
      )}
    </>
  );
}
