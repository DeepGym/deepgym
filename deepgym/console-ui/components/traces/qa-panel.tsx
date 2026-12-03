'use client';

import { useState } from 'react';
import { Badge, type BadgeTone } from '@/components/affect/badge-clean';
import { Button } from '@/components/affect/button-clean';
import { EmptyState } from '@/components/ui/empty-state';
import { Notice } from '@/components/ui/notice';
import { api, errorText } from '@/lib/api';
import type { FindingSeverity, TraceCheck, TraceFinding, TraceQA } from '@/lib/types';

const SEVERITIES: { severity: FindingSeverity; label: string; tone: BadgeTone }[] = [
  { severity: 'high', label: 'High', tone: 'danger' },
  { severity: 'medium', label: 'Medium', tone: 'warning' },
  { severity: 'info', label: 'Info', tone: 'neutral' },
];

const CHECK_LABELS: Record<TraceCheck, string> = {
  grader_tampering: 'grader tampering',
  faked_verdict: 'faked verdicts',
  suspicious_success: 'suspicious success',
  no_verdict: 'missing verdict',
  truncation: 'truncation',
};

/** A check run, kept with the trace it ran on, so another trace starts with none. */
interface CheckRun {
  traceId: string;
  running: boolean;
  result?: TraceQA;
  error?: string;
}

function FindingItem({
  finding,
  onSelectStep,
}: {
  finding: TraceFinding;
  onSelectStep: (index: number) => void;
}) {
  const { step } = finding;
  return (
    <li className="flex flex-col gap-1.5 border-t border-separator-border py-3 first:border-0">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="text-body-2-medium text-text-primary">{finding.message}</p>
          <p className="font-mono text-caption-1-medium text-text-tertiary">{CHECK_LABELS[finding.check]}</p>
        </div>
        {step !== null && (
          <Button size="sm" variant="secondary" className="shrink-0" onClick={() => onSelectStep(step)}>
            {`Step ${step}`}
          </Button>
        )}
      </div>
      <pre className="scrollbar-thin max-h-60 overflow-auto rounded-md bg-background-secondary-default px-3 py-2 font-mono text-caption-1-medium break-words whitespace-pre-wrap text-text-secondary">
        {finding.evidence}
      </pre>
    </li>
  );
}

interface QAPanelProps {
  traceId: string;
  /** Show a step of the trace (TraceStep.index, 1-based), e.g. in the page's step list. */
  onSelectStep: (index: number) => void;
}

/**
 * The trace audit: deterministic checks of one trace, run on demand. Findings are grouped by
 * severity, each with the exact text it rests on and a link to its step.
 */
export function QAPanel({ traceId, onSelectStep }: QAPanelProps) {
  const [run, setRun] = useState<CheckRun>();
  const own = run?.traceId === traceId ? run : undefined;

  const start = async () => {
    setRun({ traceId, running: true });
    let done: CheckRun;
    try {
      const path = `/traces/${encodeURIComponent(traceId)}/qa`;
      done = { traceId, running: false, result: await api<TraceQA>(path, { method: 'POST', body: '{}' }) };
    } catch (caught) {
      done = { traceId, running: false, error: errorText(caught) };
    }
    // Checks of a trace the panel has since left are dropped.
    setRun((current) => (current?.traceId === traceId ? done : current));
  };

  const result = own?.result;
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <p className="min-w-0 flex-1 text-body-2-regular text-text-secondary">
          Checks this trace for {Object.values(CHECK_LABELS).join(', ')}. They read the recorded actions and
          results; no model is called.
        </p>
        <Button size="sm" variant="secondary" loading={own?.running} onClick={() => void start()}>
          {own?.running ? 'Running checks' : result ? 'Run again' : 'Run checks'}
        </Button>
      </div>
      {own?.error && <Notice tone="error">{own.error}</Notice>}
      {result?.findings.length === 0 && (
        <EmptyState title="No findings">
          None of the checks ({result.checks.map((check) => CHECK_LABELS[check]).join(', ')}) flagged
          anything. They are heuristics over what the trace recorded, so this is not proof the episode is
          clean.
        </EmptyState>
      )}
      {result &&
        SEVERITIES.map(({ severity, label, tone }) => {
          const findings = result.findings.filter((finding) => finding.severity === severity);
          if (findings.length === 0) return null;
          return (
            <section key={severity} aria-label={`${label} findings`}>
              <h3 className="flex items-center gap-2">
                <Badge tone={tone}>{label}</Badge>
                <span className="font-mono text-caption-1-medium text-text-tertiary">{findings.length}</span>
              </h3>
              <ul>
                {findings.map((finding) => (
                  <FindingItem
                    key={`${finding.check}-${finding.step}-${finding.message}-${finding.evidence}`}
                    finding={finding}
                    onSelectStep={onSelectStep}
                  />
                ))}
              </ul>
            </section>
          );
        })}
    </div>
  );
}
