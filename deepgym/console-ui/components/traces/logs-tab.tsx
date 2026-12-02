'use client';

import { CodeBlock } from '@/components/affect/code-block-clean';
import { EmptyState } from '@/components/ui/empty-state';
import { logSections } from '@/lib/trace';
import type { Trace } from '@/lib/types';

/** Everything the trace logged, each in full: errors, verifier output and stderr, step verifiers, CLI events. */
export function LogsTab({ trace }: { trace: Trace }) {
  const sections = logSections(trace);
  if (!sections.length) {
    return (
      <EmptyState title="Nothing logged">
        No errors, verifier output, step verifier results or CLI events in this trace.
      </EmptyState>
    );
  }
  return (
    <div className="flex flex-col gap-3">
      {sections.map((section) => (
        <CodeBlock key={section.key} code={section.text} filename={section.title} wrap showLineNumbers />
      ))}
    </div>
  );
}
