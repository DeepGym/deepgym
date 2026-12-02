import { RiCloseLine } from '@remixicon/react';
import { Chip } from '@/components/base/badges/chip';

/** An active filter as a chip with a button that clears it. */
export function FilterChip({ label, onClear }: { label: string; onClear: () => void }) {
  return (
    <Chip variant="caption" color="neutral" className="gap-1 ps-2 pe-1 text-text-primary">
      <span className="font-mono">{label}</span>
      <button
        type="button"
        aria-label={`Clear ${label}`}
        onClick={onClear}
        className="flex cursor-pointer rounded-full outline-none focus-visible:ring-2 focus-visible:ring-border-focus-ring"
      >
        <RiCloseLine aria-hidden className="size-3.5" />
      </button>
    </Chip>
  );
}
