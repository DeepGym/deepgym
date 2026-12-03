import type { ReactNode } from 'react';
import { formatCost, formatCount, formatScore, formatTokens, inputTokens } from '@/lib/format';
import type { Trace, TraceStep } from '@/lib/types';
import { cx } from '@/utils/cx';
import { NOTE, NUMBER } from './styles';

interface StepFactProps {
  label: string;
  title?: string;
  /** Takes two columns, for a value too long for one. */
  wide?: boolean;
  children: ReactNode;
}

/** One labelled value of the step, the label over it. */
function StepFact({ label, title, wide, children }: StepFactProps) {
  return (
    <div className={cx('flex min-w-0 flex-col gap-0.5', wide && 'col-span-2')}>
      <dt className="text-caption-1-medium text-text-tertiary">{label}</dt>
      <dd title={title} className="min-w-0 break-words">
        {children}
      </dd>
    </div>
  );
}

/** A recorded number, or the words that stand where the trace has none. */
function Recorded({ value, missing }: { value: string | number | null; missing: string }) {
  return value === null ? <span className={NOTE}>{missing}</span> : <span className={NUMBER}>{value}</span>;
}

interface StepFactsProps {
  trace: Trace;
  step: TraceStep;
  /** The first action of the step's reply, when the step is a later one: its counts are there. */
  replyStep: TraceStep | null;
}

/**
 * The step's model, tokens, cost and exit code, and its step reward where the run has a step
 * verifier. A value the trace did not record says so, never 0.
 */
export function StepFacts({ trace, step, replyStep }: StepFactsProps) {
  const { usage } = step;
  const { model } = trace.provenance.agent;
  // What stands for a missing count: where the reply's is, or that the trace has none.
  const missingTokensNote = replyStep?.usage ? `counted on step ${replyStep.index}` : 'not recorded';
  const missingCostNote =
    replyStep && replyStep.cost_usd !== null ? `counted on step ${replyStep.index}` : 'not recorded';
  // Reasoning tokens are part of the output count, not added to it.
  const reasoning =
    usage === null || usage.reasoning_tokens === null
      ? ''
      : `, ${formatCount(usage.reasoning_tokens)} of them reasoning`;
  return (
    <dl className="grid grid-cols-[repeat(auto-fill,minmax(7.5rem,1fr))] gap-x-4 gap-y-2">
      <StepFact label="Model" wide>
        {model ? (
          <span className="font-mono text-body-2-medium text-text-primary">{model}</span>
        ) : (
          <span className={NOTE}>not recorded</span>
        )}
      </StepFact>
      <StepFact
        label="Input tokens"
        title={
          usage
            ? `${formatCount(usage.input_tokens)} input, ${formatCount(usage.cache_read_tokens)} cache read, ${formatCount(usage.cache_write_tokens)} cache write`
            : undefined
        }
      >
        <Recorded value={usage && formatTokens(inputTokens(usage))} missing={missingTokensNote} />
      </StepFact>
      <StepFact
        label="Output tokens"
        title={usage ? `${formatCount(usage.output_tokens)} output${reasoning}` : undefined}
      >
        <Recorded value={usage && formatTokens(usage.output_tokens)} missing={missingTokensNote} />
      </StepFact>
      <StepFact label="Cost">
        <Recorded
          value={step.cost_usd === null ? null : formatCost(step.cost_usd)}
          missing={missingCostNote}
        />
      </StepFact>
      <StepFact label="Exit code">
        <Recorded value={step.exit_code} missing="none" />
      </StepFact>
      {/* A run with no step verifier has no step rewards to speak of, so the fact is left out. */}
      {(step.reward !== null || trace.provenance.env.step_verifier_sha256 !== null) && (
        <StepFact label="Step reward">
          {/* A number to read, not a verdict, so it takes no verdict color: most steps of a passing
              episode earn little or nothing. A missing reward is never 0: the step verifier did
              not judge this step (the step failed, or the step verifier did). */}
          <Recorded
            value={step.reward === null ? null : formatScore(step.reward)}
            missing="no step verdict"
          />
        </StepFact>
      )}
    </dl>
  );
}
