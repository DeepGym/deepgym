'use client';

import { useMemo } from 'react';
import { CodeBlock } from '@/components/affect/code-block-clean';
import { EmptyState } from '@/components/ui/empty-state';
import { isLongLog } from '@/lib/log-pages';
import { logSections } from '@/lib/trace';
import type { Trace } from '@/lib/types';
import { LongLog } from './long-log';

/**
 * Everything the trace logged, each in full: errors, verifier output and stderr, step verifiers, CLI
 * events. A log too long to be on the page whole shows its long texts a page at a time (`LongLog`).
 */
export function LogsTab({ trace }: { trace: Trace }) {
  // Kept between renders: a long CLI run's events are tens of megabytes to write out and to measure.
  const { sections, long } = useMemo(() => {
    const sections = logSections(trace);
    return { sections, long: isLongLog(sections) };
  }, [trace]);
  if (!sections.length) {
    return (
      <EmptyState title="Nothing logged">
        No errors, verifier output, step verifier results or CLI events in this trace.
      </EmptyState>
    );
  }
  if (long) return <LongLog key={trace.trace_id} sections={sections} name={trace.trace_id} />;
  return (
    <div className="flex flex-col gap-3">
      {sections.map((section) => (
        <CodeBlock key={section.key} code={section.text} filename={section.title} wrap showLineNumbers />
      ))}
    </div>
  );
}
