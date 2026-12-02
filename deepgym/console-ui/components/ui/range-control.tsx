'use client';

import { SegmentedControl } from '@/components/affect/segmented-control-clean';
import { DEFAULT_RANGE, parseRange, RANGES, type Range } from '@/lib/stats';
import { useQueryParam } from '@/lib/use-query-param';

/** The stats time range kept in the URL (?range=24h|7d|30d; the default 7d leaves it out). */
export function useRange(): [Range, (range: Range) => void] {
  const [value, setValue] = useQueryParam('range');
  return [parseRange(value), (range) => setValue(range === DEFAULT_RANGE ? null : range)];
}

/** A window the stats can cover: one of the ranges, or every run ever. */
export type StatsWindow = Range | 'all';

const RANGE_KEYS = Object.keys(RANGES) as Range[];
const LABELS: Record<StatsWindow, string> = { '24h': '24h', '7d': '7d', '30d': '30d', all: 'All' };

interface RangeControlProps<T extends StatsWindow> {
  value: T;
  onChange: (value: T) => void;
  /** The windows offered: the ranges unless given, e.g. with 'all' after them. */
  options?: readonly T[];
  /** Span the row in equal parts: for a phone, where the control is a row of the page. */
  fullWidth?: boolean;
}

/** 24h / 7d / 30d switch for the window the stats cover. */
export function RangeControl<T extends StatsWindow = Range>({
  value,
  onChange,
  options = RANGE_KEYS as readonly StatsWindow[] as readonly T[],
  fullWidth,
}: RangeControlProps<T>) {
  return (
    <SegmentedControl
      aria-label="Time range"
      size="sm"
      fullWidth={fullWidth}
      options={options.map((option) => ({ value: option, label: LABELS[option] }))}
      value={value}
      onChange={(next) => {
        const picked = options.find((option) => option === next);
        if (picked) onChange(picked);
      }}
    />
  );
}
