'use client';

import { Select } from '@/components/affect/select-clean';

const ALL = '__all__';

interface FilterSelectProps {
  label: string;
  value: string | null;
  options: string[];
  onChange: (value: string | null) => void;
  /** How an option reads; the option itself by default. */
  format?: (option: string) => string;
}

/** Compact dropdown filter whose first option clears it ("All ..."). */
export function FilterSelect({
  label,
  value,
  options,
  onChange,
  format = (option) => option,
}: FilterSelectProps) {
  return (
    <Select
      aria-label={label}
      size="sm"
      className="min-w-36"
      options={[
        { value: ALL, label: `All ${label}` },
        ...options.map((option) => ({ value: option, label: format(option) })),
      ]}
      value={value ?? ALL}
      onChange={(next) => onChange(next === ALL ? null : next)}
    />
  );
}
