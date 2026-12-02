'use client';

import { useMemo } from 'react';
import { Tab, TabPanel, Tabs } from '@/components/base/tabs/tabs';
import { CodeBlock } from '@/components/primitives/code-block';
import { TabStrip } from '@/components/ui/tab-strip';
import { envPath, useApi } from '@/lib/api';
import { lineDiff } from '@/lib/line-diff';
import type { EnvironmentDetail, RunDetail } from '@/lib/types';

/**
 * The scored solution, verifier output and, for custom solutions, a diff against the reference.
 * A tab shows only when it has something to show.
 */
export function RunSource({ run }: { run: RunDetail }) {
  const { data: env } = useApi<EnvironmentDetail>(
    run.reference ? null : `/environments/${envPath(run.environment)}`,
  );
  const diff = useMemo(
    () => (env?.reference ? lineDiff(env.reference, run.solution) : undefined),
    [env?.reference, run.solution],
  );
  const output = [run.result?.output, run.result?.stderr].filter(Boolean).join('\n\n');

  return (
    <Tabs>
      <TabStrip aria-label="Run source">
        <Tab id="solution">Solution</Tab>
        {diff && <Tab id="diff">Diff vs reference</Tab>}
        {output && <Tab id="output">Verifier output</Tab>}
      </TabStrip>
      <TabPanel id="solution">
        <CodeBlock code={run.solution} filename={run.reference ? 'reference_solution.py' : 'solution.py'} />
      </TabPanel>
      {diff && (
        <TabPanel id="diff">
          <CodeBlock code={run.solution} filename="reference_solution.py -> solution.py" diff={diff} />
        </TabPanel>
      )}
      {output && (
        <TabPanel id="output">
          <CodeBlock code={output} filename="verifier output" wrap plain />
        </TabPanel>
      )}
    </Tabs>
  );
}
