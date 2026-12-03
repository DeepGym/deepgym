'use client';

import { useState } from 'react';
import { Button } from '@/components/affect/button-clean';
import { type FilterGroup, FilterMenu } from '@/components/affect/filter-menu-clean';
import { Popover } from '@/components/affect/popover-clean';
import { SegmentedControl } from '@/components/affect/segmented-control-clean';
import { Select } from '@/components/affect/select-clean';
import { FilterChip } from '@/components/ui/filter-chip';
import { plural } from '@/lib/format';
import type { TracePage } from '@/lib/types';
import {
  ALL_VERDICTS,
  FILTER_NAMES,
  type Filters,
  GROUPS,
  isChoice,
  optionsOf,
  SORTS,
  STATUSES,
  useGroup,
  useSort,
  useView,
  VERDICTS,
  VIEWS,
} from './trace-list-options';
import { agentName } from './trace-name';

interface ChoiceProps<T extends string> {
  label: string;
  labels: Record<T, string>;
  value: T;
  onChange: (value: T) => void;
}

/** A select over the keys of `labels`, each shown by its label. */
function Choice<T extends string>({ label, labels, value, onChange }: ChoiceProps<T>) {
  return (
    <Select
      aria-label={label}
      size="sm"
      options={optionsOf(labels)}
      value={value}
      onChange={(next) => {
        if (isChoice(labels, next)) onChange(next);
      }}
    />
  );
}

/** What a filter offers: every value a trace has, then any the URL holds that none has. */
const offered = (known: readonly string[], picked: string[]) => [...new Set([...known, ...picked])];

/** The filters picked in the menu: the row has no control of its own for them. */
const MENU_NAMES = ['environment', 'agent', 'status'] as const;

const CHIP_LABELS: Record<string, string> = { no_verdict: 'no verdict' };

/**
 * How a filter's value reads in the menu and on its chip. An agent is in words (`agentName`); the
 * value the trace recorded stays the filter's key.
 */
const valueLabel = (name: string, item: string) =>
  name === 'agent' ? agentName(item) : (CHIP_LABELS[item] ?? item);

interface FiltersProps {
  value: Filters;
  onChange: (value: Filters) => void;
  /** Every value each filter can take, once a list has loaded. */
  facets: TracePage['facets'] | undefined;
}

/** The environment, agent and status filters, in a menu behind one button. */
function MoreFilters({ value, onChange, facets }: FiltersProps) {
  const [open, setOpen] = useState(false);
  const group = (id: (typeof MENU_NAMES)[number], label: string, known: readonly string[]): FilterGroup => ({
    id,
    label,
    options: offered(known, value[id]).map((item) => ({ id: item, label: valueLabel(id, item) })),
  });
  const groups = [
    group('environment', 'Environment', facets?.environments ?? []),
    group('agent', 'Agent', facets?.agents ?? []),
    group('status', 'Status', STATUSES),
  ].filter(({ options }) => options.length > 0);
  return (
    <span className="inline-flex">
      <Button variant="secondary" aria-haspopup="dialog" aria-expanded={open} onClick={() => setOpen(!open)}>
        More filters
      </Button>
      {/* Unstyled: the menu is its own card, so the popover only places it and lifts it off the page. */}
      <Popover
        open={open}
        onClose={() => setOpen(false)}
        unstyled
        width={320}
        className="rounded-lg shadow-popover"
        aria-label="More filters"
      >
        <FilterMenu
          title="More filters"
          hints={false}
          groups={groups}
          value={Object.fromEntries(MENU_NAMES.map((name) => [name, value[name]]))}
          onChange={(next) =>
            onChange({
              ...value,
              ...Object.fromEntries(MENU_NAMES.map((name) => [name, next[name] ?? []])),
            })
          }
        />
      </Popover>
    </span>
  );
}

const ALL_MODELS = '__all__';

interface TraceFiltersProps extends FiltersProps {
  /** How many traces match the filters, once known: an unknown count is not shown as 0. */
  total: number | undefined;
}

/**
 * The filter row of the trace list: verdict, order, grouping and model, a menu for the remaining
 * filters, then how many traces match and the grid or list toggle. Every choice lives in the URL.
 */
export function TraceFilters({ value, onChange, facets, total }: TraceFiltersProps) {
  const [view, setView] = useView();
  const [sort, setSort] = useSort();
  const [group, setGroup] = useGroup();
  const { verdict, model } = value;
  // A chip for each active value its control cannot show: the menu's filters always, and a verdict
  // or a model once a link carries several (their controls show one).
  const chips = FILTER_NAMES.flatMap((name) =>
    (name === 'verdict' || name === 'model') && value[name].length < 2
      ? []
      : value[name].map((item) => ({ name, item })),
  );

  return (
    <div className="flex flex-wrap items-center gap-2">
      <SegmentedControl
        aria-label="Verdict"
        variant="buttons"
        options={optionsOf(VERDICTS)}
        value={verdict.length === 0 ? ALL_VERDICTS : verdict.length === 1 ? verdict[0] : ''}
        onChange={(next) => onChange({ ...value, verdict: next === ALL_VERDICTS ? [] : [next] })}
      />
      <Choice label="Sort" labels={SORTS} value={sort} onChange={setSort} />
      <Choice label="Group by" labels={GROUPS} value={group} onChange={setGroup} />
      <Select
        aria-label="Model"
        size="sm"
        options={[
          { value: ALL_MODELS, label: 'All models' },
          ...offered(facets?.models ?? [], model).map((name) => ({ value: name, label: name })),
        ]}
        value={model.length === 0 ? ALL_MODELS : model.length === 1 ? model[0] : null}
        // A link can hold several models; the select shows one, so it says how many.
        placeholder={`${model.length} models`}
        onChange={(next) => onChange({ ...value, model: next === ALL_MODELS ? [] : [next] })}
      />
      <MoreFilters value={value} onChange={onChange} facets={facets} />
      {chips.map(({ name, item }) => (
        <FilterChip
          key={`${name}:${item}`}
          label={`${name}: ${valueLabel(name, item)}`}
          onClear={() => onChange({ ...value, [name]: value[name].filter((other) => other !== item) })}
        />
      ))}
      <div className="ms-auto flex items-center gap-2">
        {total !== undefined && (
          <span className="text-caption-1-regular text-text-tertiary tabular-nums">
            {plural(total, 'trace')}
          </span>
        )}
        <SegmentedControl
          aria-label="View"
          variant="buttons"
          options={optionsOf(VIEWS)}
          value={view}
          onChange={setView}
        />
      </div>
    </div>
  );
}
