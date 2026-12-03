'use client';

import { SegmentedControl } from '@/components/affect/segmented-control-clean';
import { Select } from '@/components/affect/select-clean';
import { formatCount } from '@/lib/format';
import { usePhone } from '@/lib/use-phone';

interface CountFilterProps<T extends string> {
  /** Names the filter for assistive tech, e.g. "Status". */
  label: string;
  /** Each choice with how many items it shows; no count where that is not known, never a made-up 0. */
  options: { value: T; label: string; count?: number }[];
  value: T;
  onChange: (value: T) => void;
}

/**
 * A list's filter: a few choices, each with its count, as chips. Five or six chips with counts are
 * wider than a phone, and the part scrolls them sideways out of view instead of wrapping, so on a
 * phone the filter is one select with the same choices and counts.
 */
export function CountFilter<T extends string>({ label, options, value, onChange }: CountFilterProps<T>) {
  const phone = usePhone();
  if (!phone) {
    return (
      <SegmentedControl aria-label={label} size="sm" options={options} value={value} onChange={onChange} />
    );
  }
  return (
    <Select
      aria-label={label}
      size="sm"
      className="w-44"
      options={options.map(({ value, label, count }) => ({
        value,
        label: count === undefined ? label : `${label} (${formatCount(count)})`,
      }))}
      value={value}
      onChange={(next) => {
        const picked = options.find((option) => option.value === next);
        if (picked) onChange(picked.value);
      }}
    />
  );
}
