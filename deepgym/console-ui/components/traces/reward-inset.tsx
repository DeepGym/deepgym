import { RewardComponents } from '@/components/runs/score-breakdown';

/**
 * The verifier's reward components in a quiet box. The rows draw a hairline above themselves,
 * which the first one in a box does not need.
 */
export function RewardInset({ components }: { components: Record<string, number> }) {
  return (
    <div className="rounded-md bg-background-secondary-default [&_li:first-child]:border-t-0">
      <RewardComponents components={components} />
    </div>
  );
}
