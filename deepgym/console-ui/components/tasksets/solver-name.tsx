import { Chip } from '@/components/base/badges/chip';
import type { Solver } from '@/lib/types';

const SOLUTION: Record<Exclude<Solver['kind'], 'model'>, string> = {
  reference: 'Reference solution',
  pasted: 'Pasted solution',
};

/** Who made attempts: the model and agent its traces name, or which console solution it is (never a model). */
export function SolverName({ solver }: { solver: Solver }) {
  if (solver.kind !== 'model') {
    return (
      <span className="inline-flex min-w-0 items-center gap-1.5">
        <span className="text-body-2-medium text-text-primary">{SOLUTION[solver.kind]}</span>
        <Chip variant="caption" color="neutral">
          console runs
        </Chip>
      </span>
    );
  }
  return (
    <span className="flex min-w-0 flex-col">
      <span
        title={solver.model ?? undefined}
        className="truncate font-mono text-body-2-medium text-text-primary"
      >
        {solver.model ?? <span className="text-text-tertiary">model not recorded</span>}
      </span>
      <span
        title={solver.agent ?? undefined}
        className="truncate font-mono text-caption-2-medium text-text-tertiary"
      >
        {solver.agent}
      </span>
    </span>
  );
}
