/**
 * Every place outside the verdict badge and the gate rows that shows a record's error type explains
 * it the same way (`ErrorTypeName`): a job run's error, a trace's Info tab and the compare page's
 * note. Each picks the words by the record's own verdict.
 */
import { afterEach, expect, test } from 'bun:test';
import '@/test/navigation';
import { CaseComparison } from '@/components/compare/case-comparison';
import { EpisodeError } from '@/components/jobs/results-grid';
import { InfoTab } from '@/components/traces/info-tab';
import { GlossaryProvider } from '@/lib/glossary';
import { cleanup, fakeFetch, pageText, render, settle } from '@/test/dom';
import { GLOSSARY, glossaryAnswer, renderExplained, tipOnFocus } from '@/test/glossary';
import { job, noVerdict as unjudgedRun } from '@/test/job-builder';
import { noVerdict, run } from '@/test/runs';
import { detail, result } from '@/test/traces';

afterEach(cleanup);

const { solution_error, provider_error } = GLOSSARY.error_types;

test("a trace's Info tab says what its error type means for that trace", async () => {
  const judged = detail('judged', { verdict: 'fail', passed: false, score: 0, error_type: 'solution_error' });
  judged.trace.result = result({ error_type: 'solution_error', has_verdict: true, passed: false, score: 0 });
  await renderExplained(<InfoTab detail={judged} selected={0} onSelect={() => {}} withLogs={false} />);
  expect(await tipOnFocus('solution_error')).toBe(`solution_error: ${solution_error.verdict}`);
});

test('a job run shows its error type explained, then its message', async () => {
  const { episodes } = job({
    id: 'abcdef012345',
    name: 'one run',
    agent: 'claude-code',
    created_at: '2026-12-01T10:00:00Z',
    runs: [['echo', unjudgedRun('provider_error', 'HTTP 503')]],
  });
  const { container } = await renderExplained(<EpisodeError episode={episodes[0]} />);

  expect(container.textContent).toBe('provider_error: HTTP 503');
  expect(await tipOnFocus('provider_error')).toBe(`provider_error: ${provider_error.no_verdict}`);
});

test("the compare page's note names why a run has no verdict, explained", async () => {
  const unjudged = { ...run('a'), ...noVerdict('provider_error') };
  fakeFetch((url) => glossaryAnswer(url) ?? Response.json(url === '/api/runs/a' ? unjudged : run('b')));
  await render(
    <GlossaryProvider>
      <CaseComparison a={unjudged} b={run('b')} changed={false} />
    </GlossaryProvider>,
  );
  await settle();

  expect(pageText()).toContain('The run of A has no verdict (provider_error), so its cases were not judged.');
  expect(await tipOnFocus('provider_error')).toBe(`provider_error: ${provider_error.no_verdict}`);
});
