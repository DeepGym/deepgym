import { RiCloseLine } from '@remixicon/react';
import { Button } from '@/components/affect/button-clean';

/** An active filter; pressing it clears the filter. */
export function FilterChip({ label, onClear }: { label: string; onClear: () => void }) {
  return (
    <Button
      variant="secondary"
      size="sm"
      iconRight={<RiCloseLine aria-hidden />}
      aria-label={`Clear ${label}`}
      onClick={onClear}
    >
      <span className="font-mono">{label}</span>
    </Button>
  );
}
