'use client';

import { RiDownloadLine, RiFileCopyLine } from '@remixicon/react';
import { useState } from 'react';
import { Button } from '@/components/base/buttons/button';
import { errorText } from '@/lib/api';
import type { JobDetail } from '@/lib/types';

/** Copy the job, every run included, as JSON, or download it as job-<id>.json. */
export function JobExport({ job }: { job: JobDetail }) {
  const [note, setNote] = useState<string>();
  const json = () => JSON.stringify(job, null, 2);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(json());
      setNote('Copied');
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
      <Button variant="secondary" leadingIcon={RiFileCopyLine} onClick={copy}>
        Copy JSON
      </Button>
      <Button variant="secondary" leadingIcon={RiDownloadLine} onClick={download}>
        Download JSON
      </Button>
      {note && (
        <span role="status" className="text-caption-1-medium text-text-secondary">
          {note}
        </span>
      )}
    </>
  );
}
