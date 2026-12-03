import { ExplainedName } from '@/components/ui/explained-name';
import { MetricStrip } from '@/components/ui/metric-strip';
import { Stat } from '@/components/ui/stat';
import { statusLabel } from '@/components/ui/status-badge';
import { VerdictSwatch, type VerdictTone } from '@/components/ui/verdict-bar';
import { formatDuration, formatScore } from '@/lib/format';
import { errorWords, useGlossary } from '@/lib/glossary';
import type { RunDetail } from '@/lib/types';

/**
 * Where the run stands, as a word and the fill that word has in a verdict bar: its status until it
 * finishes, then its verdict. A run nothing judged is hatched and neutral, never a failure.
 */
function standing(run: RunDetail): { word: string; tone?: VerdictTone } {
  if (run.has_verdict === null) {
    return { word: statusLabel(run.status), tone: run.status === 'running' ? 'running' : undefined };
  }
  if (!run.has_verdict) return { word: 'no verdict', tone: 'none' };
  return run.passed ? { word: 'pass', tone: 'pass' } : { word: 'fail', tone: 'fail' };
}

/**
 * The run's four headline facts, in the size every page gives its headline figures. The first says
 * where the run stands, with the error type under it when there is one and what that means for a
 * run with this verdict or without one in its tooltip; the last where it ran, and the mode that was
 * asked for when that is another word.
 */
export function RunSummary({ run }: { run: RunDetail }) {
  const glossary = useGlossary();
  const { word, tone } = standing(run);
  const reason = run.error_type && (
    <ExplainedName name={run.error_type} words={errorWords(glossary, run.error_type, run.has_verdict)} />
  );
  return (
    <MetricStrip>
      <Stat label="Verdict" value={word} mark={tone && <VerdictSwatch tone={tone} />} note={reason} />
      <Stat label="Score" value={formatScore(run.score)} />
      <Stat label="Duration" value={formatDuration(run.duration_ms)} />
      <Stat
        label="Provider"
        value={run.provider}
        note={run.mode === run.provider ? null : `${run.mode} mode`}
      />
    </MetricStrip>
  );
}
