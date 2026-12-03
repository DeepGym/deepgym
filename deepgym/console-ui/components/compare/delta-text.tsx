import { DELTA_TONE } from '@/components/ui/stat';
import type { Delta } from '@/lib/stats';

/** A signed change in the tone of whether it is an improvement, or a dash when there is none to show. */
export function DeltaText({ delta }: { delta: Delta | null }) {
  if (!delta) return <span className="text-text-tertiary">-</span>;
  return <span className={DELTA_TONE[delta.tone]}>{delta.change}</span>;
}
