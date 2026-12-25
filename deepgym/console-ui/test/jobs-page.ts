/**
 * The API behind the jobs page, for its tests: the agents and API keys its New job dialog offers,
 * two environments of each kind, an imported Harbor task and a gym its author tagged `harbor`, and a
 * job whose totals are written by hand, so a test can set one field of it; the jobs in `jobs.ts` are counted from their runs. The dialog lists environments in
 * the runs page's picker, so they are that page's made-up environments.
 */

import type {
  AgentOption,
  EnvironmentSummary,
  JobCreate,
  JobPage,
  JobProviders,
  JobSummary,
} from '@/lib/types';
import { fakeFetch } from '@/test/dom';
import { env } from '@/test/runs-page';

const agent = (fields: Partial<AgentOption> & Pick<AgentOption, 'kind' | 'env_kind'>): AgentOption => ({
  label: fields.kind,
  provider: 'anthropic',
  cli: false,
  unavailable: null,
  ...fields,
});

const PROVIDERS: JobProviders = {
  providers: [
    { provider: 'anthropic', env_var: 'ANTHROPIC_API_KEY', key_set: true },
    { provider: 'openai', env_var: 'OPENAI_API_KEY', key_set: false },
  ],
  agents: [
    agent({ kind: 'anthropic-completion', env_kind: 'single-turn', label: 'Anthropic reply' }),
    agent({ kind: 'anthropic-tool', env_kind: 'multi-turn', unavailable: 'no tools here' }),
    agent({ kind: 'claude-code', env_kind: 'multi-turn', label: 'Claude Code CLI', cli: true }),
    agent({
      kind: 'openai-computer',
      env_kind: 'computer-use',
      label: 'OpenAI computer use',
      provider: 'openai',
      unavailable: 'OPENAI_API_KEY is not set',
    }),
  ],
};

export const job = (id: string, fields: Partial<JobSummary> = {}): JobSummary => ({
  id,
  name: '',
  environments: ['sorting', 'two_sum', 'fizzbuzz'],
  agent: 'anthropic-completion',
  model: 'demo-model-a',
  repeats: 2,
  mode: 'local',
  provider: 'local',
  max_seconds: null,
  created_at: '2026-10-13T10:00:00Z',
  cancelled_at: null,
  status: 'completed',
  episode_count: 6,
  finished: 6,
  running: 0,
  queued: 0,
  cancelled: 0,
  judged: 4,
  passed: 3,
  no_verdict: 2,
  mean_score: 0.8,
  pass_at_1: 0.75,
  ...fields,
});

/** The API: POST /jobs answers with job j1; the list is `page`. */
export function serve(page: JobPage = { jobs: [], total: 0 }) {
  const posts: JobCreate[] = [];
  const requested: string[] = [];
  fakeFetch((url, init) => {
    if (init?.method === 'POST') {
      posts.push(JSON.parse(String(init.body)));
      return Response.json(job('j1'));
    }
    requested.push(url);
    if (url === '/api/jobs/providers') return Response.json(PROVIDERS);
    if (url === '/api/runs/config') return Response.json({ local_custom_code: true });
    if (url.startsWith('/api/environments?kind=')) {
      const kind = url.split('=')[1] as EnvironmentSummary['kind'];
      const rows = [env(`${kind}-a`, kind), env(`${kind}-b`, kind)];
      if (kind === 'single-turn') {
        rows.push({ ...env('imported'), type: 'tool-use', domain: 'terminal', tags: ['harbor'] });
        rows.push({ ...env('berths'), tags: ['harbor', 'scheduling'] });
      }
      return Response.json(rows);
    }
    return Response.json(page);
  });
  return { posts, requested };
}
