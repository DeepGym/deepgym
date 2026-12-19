'use client';

import { useEffect, useState } from 'react';
import { Card } from '@/components/ui/card';
import { api, envPath, errorText } from '@/lib/api';
import { lineWords } from '@/lib/markdown';
import type { EnvironmentDetail } from '@/lib/types';
import { TaskText } from './task-text';

const lines = (task: string) =>
  task
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean);

/**
 * The line that tells a task apart: its first line that some other task lacks, else its first line.
 * ponytail: one line by plain text match; show a diff of the statements if tasks differ in ways
 * one line cannot carry.
 */
export function preview(task: string, all: string[]): string {
  const others = all.filter((other) => other !== task).map((other) => new Set(lines(other)));
  const own = lines(task);
  const line = own.find((item) => others.some((set) => !set.has(item))) ?? own[0] ?? '';
  // Its words, as a title shows them: no heading or list marker, no inline marks.
  return lineWords(line);
}

type Loaded = { task: string } | { error: string };

/** Every task's statement: the first is already here, the rest are fetched as the tab opens. */
function useTasks(env: EnvironmentDetail): (Loaded | undefined)[] {
  const [loaded, setLoaded] = useState<(Loaded | undefined)[]>(() =>
    Array.from({ length: env.variants }, (_, index) => (index === 0 ? { task: env.task } : undefined)),
  );
  useEffect(() => {
    let live = true;
    const load = async (variant: number) => {
      let result: Loaded;
      try {
        result = {
          task: (await api<EnvironmentDetail>(`/environments/${envPath(env.id)}?variant=${variant}`)).task,
        };
      } catch (caught) {
        result = { error: errorText(caught) };
      }
      if (live) setLoaded((previous) => previous.with(variant, result));
    };
    for (let variant = 1; variant < env.variants; variant++) void load(variant);
    return () => {
      live = false;
    };
  }, [env.id, env.variants]);
  return loaded;
}

/** Every task (variant) of the environment, each shown by the line that tells it apart and opening to its statement. */
export function TasksTab({ env }: { env: EnvironmentDetail }) {
  const loaded = useTasks(env);
  const all = loaded.flatMap((item) => (item && 'task' in item ? [item.task] : []));
  return (
    <Card flush>
      <div className="divide-y divide-separator-border">
        {loaded.map((item, index) => (
          <details key={index} className="group px-4 py-2" open={env.variants === 1}>
            <summary className="flex cursor-pointer items-baseline gap-3 rounded-md outline-none focus-visible:ring-2 focus-visible:ring-border-focus-ring">
              <span className="shrink-0 text-body-2-medium text-text-primary">Task {index + 1}</span>
              <span className="shrink-0 font-mono text-caption-1-regular text-text-tertiary">
                variant {index}
              </span>
              <span className="min-w-0 truncate text-body-2-regular text-text-secondary group-open:invisible">
                {item === undefined ? (
                  <span className="text-text-tertiary">Loading</span>
                ) : 'error' in item ? (
                  <span className="text-verdict-fail">Could not load: {item.error}</span>
                ) : (
                  preview(item.task, all)
                )}
              </span>
            </summary>
            {item && (
              <div className="pt-2 pb-1">
                {'task' in item ? (
                  <TaskText source={item.task} />
                ) : (
                  <p role="alert" className="text-body-2-regular text-verdict-fail">
                    Could not load task {index + 1}: {item.error}
                  </p>
                )}
              </div>
            )}
          </details>
        ))}
      </div>
    </Card>
  );
}
