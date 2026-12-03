'use client';

import { useId, useMemo } from 'react';
import { CodeBlock } from '@/components/affect/code-block-clean';
import { SegmentedControl } from '@/components/affect/segmented-control-clean';
import { envPath, useApi } from '@/lib/api';
import { diffText, lineDiff } from '@/lib/line-diff';
import type { EnvironmentDetail, RunDetail } from '@/lib/types';
import { useUrlTab } from '@/lib/use-query-param';

type TabId = 'solution' | 'diff' | 'output';

/**
 * The scored solution, verifier output and, for custom solutions, a diff against the reference.
 * A tab shows only when it has something to show, and the one chosen is kept in the address
 * (?source=), so a refresh or a pasted link opens on it.
 */
export function RunSource({ run }: { run: RunDetail }) {
  const { data: env } = useApi<EnvironmentDetail>(
    run.reference ? null : `/environments/${envPath(run.environment)}`,
  );
  // The whole solution as a diff against the reference, written out as text: every line starts
  // with its mark, and the added and removed lines are highlighted.
  const diff = useMemo(
    () => (env?.reference ? diffText(lineDiff(env.reference, run.solution)) : undefined),
    [env?.reference, run.solution],
  );
  const output = [run.result?.output, run.result?.stderr].filter(Boolean).join('\n\n');
  const panelId = useId();
  const tabs: { value: TabId; label: string }[] = [
    { value: 'solution', label: 'Solution' },
    ...(diff ? [{ value: 'diff' as const, label: 'Diff vs reference' }] : []),
    ...(output ? [{ value: 'output' as const, label: 'Verifier output' }] : []),
  ];
  // The address may name a tab this run does not have: it then opens on its solution.
  const [{ value: tab, label }, setTab] = useUrlTab('source', tabs);

  return (
    <div className="flex flex-col gap-3">
      <SegmentedControl
        variant="underline"
        kind="tabs"
        aria-label="Run source"
        options={tabs.map((option) => ({ ...option, controls: panelId }))}
        value={tab}
        onChange={setTab}
      />
      <div role="tabpanel" id={panelId} aria-label={label}>
        {tab === 'solution' && (
          <CodeBlock
            code={run.solution}
            filename={run.reference ? 'reference_solution.py' : 'solution.py'}
            language="python"
            showLineNumbers
          />
        )}
        {tab === 'diff' && diff && (
          <CodeBlock
            code={diff.text}
            filename={`reference_solution.py -> solution.py, +${diff.added} -${diff.removed}`}
            highlightLines={diff.changed}
          />
        )}
        {tab === 'output' && <CodeBlock code={output} filename="verifier output" wrap />}
      </div>
    </div>
  );
}
