import { formatScore } from '@/lib/format';
import { scoreTone, type Tone } from '@/lib/verdict';
import { cx } from '@/utils/cx';

/** The bar fill of each score band, for any bar that stands for a judged score. */
export const SCORE_FILL: Record<Tone, string> = {
  good: 'bg-verdict-pass-solid',
  warn: 'bg-verdict-partial-solid',
  bad: 'bg-verdict-fail-solid',
};

interface ScoreBarProps {
  score: number | null;
  /**
   * The color of the verdict the bar sits beside, in a row that has one: a row never says a verdict
   * in one color and its score in another. Without it the bar takes the band of its score.
   */
  tone?: Tone;
  className?: string;
}

/** Score in [0, 1] as a thin bar plus its value; a dash while unknown. */
export function ScoreBar({ score, tone, className }: ScoreBarProps) {
  if (score === null) return <span className="text-caption-1-medium text-text-tertiary">-</span>;
  const percent = Math.round(score * 100);
  return (
    <div className={cx('flex items-center gap-2', className)}>
      <div aria-hidden className="h-1.5 w-12 overflow-hidden rounded-full bg-background-tertiary-default">
        <div
          className={cx('h-full rounded-full', SCORE_FILL[tone ?? scoreTone(score)])}
          style={{ width: `${percent}%` }}
        />
      </div>
      <span className="w-9 text-caption-1-medium text-text-primary tabular-nums">{formatScore(score)}</span>
    </div>
  );
}
