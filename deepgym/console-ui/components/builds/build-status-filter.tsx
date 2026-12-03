'use client';

import { CountFilter } from '@/components/ui/count-filter';
import { statusLabel } from './build';
import { BUILD_STATUSES } from './types';

/** The option for every build: no status, as the address has it. */
const ALL = '';

/** A status as the filter names it: its words in sentence case, "Gate passed". */
function optionLabel(status: string): string {
  const words = statusLabel(status);
  return words.charAt(0).toUpperCase() + words.slice(1);
}

interface BuildStatusFilterProps {
  /** Builds per status; undefined until a list has sent them. */
  counts: Record<string, number> | undefined;
  /** The status the list is filtered to; null for every build. */
  picked: string | null;
  onPick: (status: string | null) => void;
}

/**
 * The row above the builds list: every build, then each status that has builds, with its count.
 * The picked status stays when no build has it, and a status this page does not know is offered as
 * sent, unless it is a known one in another case ("Running"). With nothing to choose between, there
 * is no row.
 */
export function BuildStatusFilter({ counts = {}, picked, onPick }: BuildStatusFilterProps) {
  // Read through a map: the address can name any word, and on a plain object "__proto__" or
  // "constructor" finds what every object has, not a count.
  const counted = new Map(Object.entries(counts));
  // The statuses this page knows in their order, then any other the list counted or the address names.
  const ordered = new Set([...BUILD_STATUSES, ...counted.keys()]);
  if (picked && !ordered.values().some((status) => status.toLowerCase() === picked.toLowerCase())) {
    ordered.add(picked);
  }
  const statuses = [...ordered].filter((status) => counted.get(status) || status === picked);
  if (statuses.length === 0) return null;

  // A number only where the list counted: an unknown count is never shown as 0.
  const total = counted.size ? [...counted.values()].reduce((sum, count) => sum + count, 0) : undefined;
  return (
    <div className="p-3">
      <CountFilter
        label="Status"
        options={[
          { value: ALL, label: 'All', count: total },
          ...statuses.map((status) => ({
            value: status,
            label: optionLabel(status),
            count: counted.get(status),
          })),
        ]}
        value={picked ?? ALL}
        onChange={(next) => onPick(next === ALL ? null : next)}
      />
    </div>
  );
}
