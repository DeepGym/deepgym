import type { Action, RunResult, TraceDetail, TraceRow, TraceStep } from '@/lib/types';

/** Wire-shaped traces for the trace list and inspector tests. */

export const action = (fields: Partial<Action> = {}): Action => ({
  action_type: 'bash',
  content: '',
  x: null,
  y: null,
  to_x: null,
  to_y: null,
  path: null,
  amount: 1,
  events: [],
  tool: null,
  arguments: {},
  ...fields,
});

export const result = (fields: Partial<RunResult> = {}): RunResult => ({
  score: 1,
  passed: true,
  output: 'notes/out.txt says hello',
  stderr: '',
  exit_code: 0,
  execution_time_ms: 12.5,
  sandbox_id: 'local-session',
  reward_components: null,
  metrics: null,
  seed: null,
  truncated: false,
  error_type: null,
  cases: null,
  isolation: 'none',
  has_verdict: true,
  ...fields,
});

export const step = (index: number, fields: Partial<TraceStep> = {}): TraceStep => ({
  index,
  action: action({ content: 'ls' }),
  messages: [],
  observation: { content: '', step: index, done: false, screenshot: null, metadata: { exit_code: 0 } },
  applied: true,
  reward: null,
  step_verifier: null,
  error: null,
  timestamp: '2026-10-01T12:00:01Z',
  duration_ms: 40,
  exit_code: 0,
  ...fields,
});

/** Four steps in three turns: a command and a file write from one reply, a rewrite of that file, then done. */
export const STEPS: TraceStep[] = [
  step(1, {
    action: action({ content: 'mkdir -p notes && echo hello > notes/out.txt' }),
    messages: [
      { role: 'system', content: 'You are a shell agent.', token_ids: null, logprobs: null },
      { role: 'user', content: 'Write hello to notes/out.txt.', token_ids: null, logprobs: null },
      { role: 'assistant', content: 'Making the file.', token_ids: [1, 2], logprobs: [-0.5, -0.25] },
    ],
    reward: 0.5,
    step_verifier: { score: 0.5, details: 'out.txt exists' },
  }),
  step(2, {
    action: action({ action_type: 'write_file', path: 'notes/plan.md', content: 'step one' }),
    observation: { content: '', step: 2, done: false, screenshot: null, metadata: null },
    exit_code: null,
  }),
  step(3, {
    action: action({ action_type: 'write_file', path: 'notes/plan.md', content: 'step two' }),
    messages: [{ role: 'assistant', content: 'Revising the plan.', token_ids: null, logprobs: null }],
    observation: { content: '', step: 3, done: false, screenshot: null, metadata: null },
    exit_code: null,
  }),
  step(4, {
    action: action({ action_type: 'done' }),
    messages: [{ role: 'assistant', content: 'done', token_ids: null, logprobs: null }],
    observation: { content: '', step: 4, done: true, screenshot: null, metadata: null },
    exit_code: null,
  }),
];

export const row = (id: string, fields: Partial<TraceRow> = {}): TraceRow => ({
  id,
  environment: 'write_notes',
  agent: 'react-shell',
  model: 'Qwen/Qwen3-8B',
  provider: 'local',
  status: 'complete',
  verdict: 'pass',
  has_verdict: true,
  score: 1,
  passed: true,
  error_type: null,
  error: null,
  steps: 4,
  duration_ms: 4000,
  started_at: '2026-10-01T12:00:00Z',
  finished_at: '2026-10-01T12:00:04Z',
  ...fields,
});

/** The provider failed, so nothing judged the episode: no score, no pass. */
export const UNJUDGED: Partial<TraceRow> = {
  verdict: 'no_verdict',
  has_verdict: false,
  score: null,
  passed: null,
  error_type: 'provider_error',
};

export function detail(id: string, fields: Partial<TraceRow> = {}, steps = STEPS): TraceDetail {
  const listed = row(id, fields);
  const scored = listed.status === 'complete';
  return {
    ...listed,
    prior_grades: [],
    trace: {
      schema_version: '1.1',
      trace_id: id,
      task: 'Write hello to notes/out.txt, then finish.',
      provenance: {
        env: {
          name: listed.environment,
          variant: 2,
          seed: 7,
          environment_sha256: 'e'.repeat(64),
          task_sha256: 't'.repeat(64),
          verifier_sha256: 'v'.repeat(64),
          step_verifier_sha256: 's'.repeat(64),
          reference_sha256: null,
          image: null,
          image_digest: null,
          digest_unavailable: 'not resolved: local session',
          snapshot: null,
        },
        agent: { name: listed.agent, version: '1.2.0', model: listed.model, sampling: { temperature: 0.7 } },
        provider: listed.provider,
        deepgym_version: '0.6.2',
        deepgym_commit: 'abc54173',
        deepgym_dirty: false,
        started_at: listed.started_at,
      },
      initial_observation: { content: '$ ', step: 0, done: false, screenshot: null, metadata: null },
      steps,
      result: scored
        ? listed.has_verdict
          ? result({ score: listed.score ?? 0, passed: listed.passed ?? false })
          : result({
              score: 0,
              passed: false,
              exit_code: 1,
              error_type: listed.error_type,
              output: 'Not graded: model unreachable',
              has_verdict: false,
            })
        : null,
      prior_results: [],
      error: listed.error,
      finished_at: listed.finished_at,
      turns: [[1, 2], [3], [4]],
      status: listed.status,
      has_verdict: listed.has_verdict,
    },
  };
}
