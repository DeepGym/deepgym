import { NameLine } from '@/components/ui/name-column';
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
 * the same model, or none was recorded, the agent is all that tells them apart. With room a line
 * that does not fit is cut, whole in its tooltip; a narrow table wraps it (`NameLine`).
 */
export function SolverName({ solver }: { solver: Solver }) {
  const name = solver.kind === 'model' ? solver.model : SOLUTION[solver.kind];
  const direct = solver.kind !== 'model';
  const note = direct ? 'direct runs' : solver.agent;
  return (
    <span className={cx('flex min-w-0 flex-col', !direct && 'font-mono')}>
      <NameLine
        text={name ?? 'model not recorded'}
        className={cx('text-body-2-medium', name === null ? 'text-text-tertiary' : 'text-text-primary')}
      />
      {note && <NameLine text={note} className="text-caption-1-regular text-text-tertiary" />}
    </span>
  );
}
