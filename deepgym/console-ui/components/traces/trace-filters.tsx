'use client';

import { RiFilter3Line } from '@remixicon/react';
import { type FilterGroup, FilterMenu, type FilterValue } from '@/components/affect/filter-menu';
import { Dropdown, DropdownPopover, DropdownTrigger } from '@/components/base/dropdown/dropdown';
import { FilterChip } from '@/components/ui/filter-chip';
import type { TracePage } from '@/lib/types';

/** The list filters, as named in the URL and the API. */
export const FILTER_NAMES = ['verdict', 'status', 'environment', 'agent', 'model'] as const;

const LABELS: Record<string, string> = { no_verdict: 'no verdict' };
const label = (value: string) => LABELS[value] ?? value;
const options = (values: readonly string[]) => values.map((value) => ({ id: value, label: label(value) }));

function groups(facets: TracePage['facets'] | undefined): FilterGroup[] {
  const all: FilterGroup[] = [
    { id: 'verdict', label: 'Verdict', options: options(['pass', 'fail', 'no_verdict']) },
    { id: 'status', label: 'Status', options: options(['complete', 'incomplete']) },
    { id: 'environment', label: 'Environment', options: options(facets?.environments ?? []) },
    { id: 'agent', label: 'Agent', options: options(facets?.agents ?? []) },
    { id: 'model', label: 'Model', options: options(facets?.models ?? []) },
  ];
  return all.filter((group) => group.options.length > 0);
}

interface TraceFiltersProps {
  value: FilterValue;
  onChange: (value: FilterValue) => void;
  /** Every value each filter can take, once the first page has loaded. */
  facets: TracePage['facets'] | undefined;
}

/**
 * A Filters button opening the grouped filter menu, then each active filter as a chip that
 * clears it, including values no trace has (a link from another page can set one).
 */
export function TraceFilters({ value, onChange, facets }: TraceFiltersProps) {
  const active = FILTER_NAMES.flatMap((name) => (value[name] ?? []).map((item) => ({ name, item })));
  return (
    <>
      <Dropdown>
        <DropdownTrigger className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-border-button-default bg-background-primary-default px-2.5 text-body-medium text-text-primary shadow-xs hover:bg-background-primary-hover">
          <RiFilter3Line aria-hidden className="size-4 text-foreground-icon-secondary" />
          Filters
          {active.length > 0 && (
            <span className="rounded-full bg-background-tertiary-default px-1.5 text-caption-1-medium text-text-primary tabular-nums">
              {active.length}
            </span>
          )}
        </DropdownTrigger>
        <DropdownPopover
          aria-label="Trace filters"
          className="w-80 border-0 bg-transparent p-0 shadow-none"
          dialogClassName="gap-0"
        >
          <FilterMenu
            groups={groups(facets)}
            value={value}
            onChange={onChange}
            defaultOpen={['verdict', 'environment']}
            title="Filter traces"
          />
        </DropdownPopover>
      </Dropdown>
      {active.map(({ name, item }) => (
        <FilterChip
          key={`${name}:${item}`}
          label={`${name}: ${label(item)}`}
          onClear={() => onChange({ ...value, [name]: value[name].filter((other) => other !== item) })}
        />
      ))}
    </>
  );
}
