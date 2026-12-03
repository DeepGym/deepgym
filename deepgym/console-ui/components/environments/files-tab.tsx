'use client';

import { useState } from 'react';
import { CodeBlock } from '@/components/affect/code-block-clean';
import { Select } from '@/components/affect/select-clean';
import { ChoiceChips } from '@/components/ui/choice-chips';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { envPath, useApi } from '@/lib/api';
import type { EnvironmentDetail } from '@/lib/types';

interface EnvFile {
  id: string;
  name: string;
  code: string;
  language?: string;
  wrap?: boolean;
}

/** One task's files: its statement, the verifier, the reference (when it has one) and its registry.json entry. */
function filesOf(env: EnvironmentDetail): EnvFile[] {
  const single = env.kind === 'single-turn';
  const reference: EnvFile | null =
    single && env.reference
      ? { id: 'reference', name: 'reference_solution.py', code: env.reference, language: 'python' }
      : !single && env.reference_actions
        ? {
            id: 'reference',
            name: 'reference_actions.json',
            code: JSON.stringify(env.reference_actions, null, 2),
            language: 'json',
          }
        : null;
  return [
    { id: 'task', name: 'task.md', code: env.task, wrap: true },
    {
      id: 'verifier',
      name: single ? 'verifier.py' : 'final_verifier.py',
      code: env.verifier,
      language: 'python',
    },
    ...(reference ? [reference] : []),
    { id: 'entry', name: 'registry.json', code: JSON.stringify(env.metadata, null, 2), language: 'json' },
  ];
}

/** The files of any one of an environment's tasks; the first task's are already loaded. */
export function FilesTab({ env }: { env: EnvironmentDetail }) {
  const [variant, setVariant] = useState(0);
  const [picked, setPicked] = useState('task');
  const { data, error } = useApi<EnvironmentDetail>(
    variant === 0 ? null : `/environments/${envPath(env.id)}?variant=${variant}`,
  );
  const shown = variant === 0 ? env : data;
  const files = shown ? filesOf(shown) : [];
  const file = files.find((item) => item.id === picked) ?? files[0];
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2">
        {env.variants > 1 && (
          <Select
            aria-label="Task"
            size="sm"
            className="min-w-44"
            options={Array.from({ length: env.variants }, (_, index) => ({
              value: String(index),
              label: `Task ${index + 1} (variant ${index})`,
            }))}
            value={String(variant)}
            onChange={(value) => setVariant(Number(value))}
          />
        )}
        {file && (
          // Whole file names: on a row too narrow for them they wrap, never cut or scroll away.
          <ChoiceChips
            label="File"
            options={files.map((item) => ({ value: item.id, label: item.name }))}
            value={file.id}
            onChange={setPicked}
          />
        )}
      </div>
      {error ? (
        <div role="alert">
          <EmptyState title={`Could not load task ${variant + 1}.`}>{error}</EmptyState>
        </div>
      ) : file ? (
        <CodeBlock
          key={`${variant}-${file.id}`}
          code={file.code}
          filename={file.name}
          language={file.language}
          wrap={file.wrap}
          showLineNumbers
        />
      ) : (
        <Loading label={`Loading task ${variant + 1}`} />
      )}
    </div>
  );
}
