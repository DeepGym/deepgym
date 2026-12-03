import type { Solver } from '@/lib/types';
import { cx } from '@/utils/cx';

const SOLUTION: Record<Exclude<Solver['kind'], 'model'>, string> = {
  reference: 'Reference solution',
  pasted: 'Pasted solution',
};

/** A model in one word, for a stat's note: its model, or its agent when no model was recorded. */
export const modelLabel = (solver: Solver): string => solver.model ?? solver.agent ?? '';

/**
 * Who made attempts: the model, then on a line of its own the agent its traces name, or which
 * directly run solution it is (never a model). The second line always shows: where two rows have
 * the same model, or none was recorded, the agent is all that tells them apart. A line that does
 * not fit is cut, whole in its tooltip.
 */
export function SolverName({ solver }: { solver: Solver }) {
  const name = solver.kind === 'model' ? solver.model : SOLUTION[solver.kind];
  const direct = solver.kind !== 'model';
  const note = direct ? 'direct runs' : solver.agent;
  return (
    <span className={cx('flex min-w-0 flex-col', !direct && 'font-mono')}>
      <span title={name ?? undefined} className="truncate text-body-2-medium text-text-primary">
        {name ?? <span className="text-text-tertiary">model not recorded</span>}
      </span>
      {note && (
        <span title={note} className="truncate text-caption-1-regular text-text-tertiary">
          {note}
        </span>
      )}
    </span>
  );
}
