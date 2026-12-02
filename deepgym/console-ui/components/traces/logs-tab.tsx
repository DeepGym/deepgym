'use client';

import { RiFileList3Line } from '@remixicon/react';
import { CodeBlock } from '@/components/primitives/code-block';
import { EmptyState } from '@/components/ui/empty-state';
import { logSections } from '@/lib/trace';
import type { Trace } from '@/lib/types';

/** Everything the trace logged, each in full: errors, verifier output and stderr, step verifiers, CLI events. */
export function LogsTab({ trace }: { trace: Trace }) {
  const sections = logSections(trace);
  if (!sections.length) {
    return (
      <EmptyState icon={RiFileList3Line} title="Nothing logged">
        No errors, verifier output, step verifier results or CLI events in this trace.
      </EmptyState>
    );
  }
  return (
    <div className="flex flex-col gap-3">
      {sections.map((section) => (
        <CodeBlock key={section.key} code={section.text} filename={section.title} wrap plain />
      ))}
    </div>
  );
}
