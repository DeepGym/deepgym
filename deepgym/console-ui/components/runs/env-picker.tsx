'use client';

import { RiCheckLine } from '@remixicon/react';
import { useState } from 'react';
import { ListBox, ListBoxItem } from 'react-aria-components';
import { Button } from '@/components/affect/button-clean';
import { TextField } from '@/components/affect/text-field-clean';
import { LoadError } from '@/components/ui/not-loaded';
import { matches } from '@/lib/format';
import type { EnvironmentSummary } from '@/lib/types';
import { cx } from '@/utils/cx';

interface EnvPickerProps {
  /** Undefined until the environments arrive, so an empty list is not read as "none match". */
  envs: EnvironmentSummary[] | undefined;
  /** Why the environments did not load, said under the list. */
  error?: string;
  selected: Set<string>;
  onChange: (next: Set<string>) => void;
}

/** Searchable multi-select of environments (Space toggles, arrow keys move); a check marks each chosen one. */
export function EnvPicker({ envs, error, selected, onChange }: EnvPickerProps) {
  const [query, setQuery] = useState('');
  const shown = (envs ?? []).filter((env) => matches(query, env.name, env.id, env.family, env.domain));

  return (
    <div className="flex flex-col gap-2">
      <div className="flex min-h-6 items-center justify-between gap-2">
        <span className="text-caption-1-medium text-text-secondary">Environments</span>
        <span className="flex items-center gap-2 text-caption-1-medium text-text-tertiary">
          {selected.size} selected
          {selected.size > 0 && (
            <Button variant="ghost" size="sm" onClick={() => onChange(new Set())}>
              Clear
            </Button>
          )}
        </span>
      </div>
      <TextField
        size="sm"
        placeholder="Filter environments"
        aria-label="Filter environments"
        value={query}
        onChange={(event) => setQuery(event.target.value)}
      />
      <ListBox
        aria-label="Environments"
        selectionMode="multiple"
        items={shown}
        selectedKeys={selected}
        onSelectionChange={(keys) =>
          onChange(new Set(keys === 'all' ? shown.map((env) => env.id) : [...keys].map(String)))
        }
        renderEmptyState={() => (
          <p className="px-2 py-1.5 text-body-2-regular text-text-tertiary">
            {envs?.length === 0
              ? 'No environments yet'
              : envs
                ? 'No environment matches'
                : error
                  ? 'Not loaded'
                  : 'Loading environments'}
          </p>
        )}
        className="scrollbar-thin flex max-h-52 flex-col overflow-y-auto rounded-md border border-separator-border bg-background-primary-default p-1 outline-none"
      >
        {(env) => (
          <ListBoxItem
            id={env.id}
            textValue={env.name}
            className={({ isFocused }) =>
              cx(
                'flex min-h-7 cursor-pointer items-center gap-2 rounded-sm px-2 outline-none',
                isFocused && 'bg-background-secondary-hover',
              )
            }
          >
            {({ isSelected }) => (
              <>
                <RiCheckLine
                  aria-hidden
                  className={cx('size-3.5 shrink-0 text-accent', !isSelected && 'invisible')}
                />
                <span
                  title={env.name}
                  className="min-w-0 flex-1 truncate text-body-2-medium text-text-primary"
                >
                  {env.name}
                </span>
                <span title={env.id} className="truncate font-mono text-caption-2-medium text-text-tertiary">
                  {env.id}
                </span>
              </>
            )}
          </ListBoxItem>
        )}
      </ListBox>
      <LoadError what="environments" error={error} />
    </div>
  );
}
