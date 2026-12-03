import type {
  Action,
  CaseResult,
  Observation,
  RunResult,
  TraceDetail,
  TraceFinding,
  TraceMessage,
  TracePage,
  TraceRow,
  TraceStep,
  Usage,
} from '@/lib/types';

/** Wire-shaped traces for the trace list and trace page tests. */

export const usage = (fields: Partial<Usage> = {}): Usage => ({
  input_tokens: 0,
  output_tokens: 0,
  cache_read_tokens: 0,
  cache_write_tokens: 0,
  reasoning_tokens: null,
  ...fields,
});

/** An observation holding the screenshot of frame `frame`, as the detail route links it. */
export const shot = (traceId: string, frame: number): Observation => ({
  content: '',
  step: frame,
  done: false,
  screenshot: `/api/traces/${traceId}/steps/${frame}/screenshot`,
  metadata: null,
});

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

/** A check as a desktop verifier reports it: its id, verdict and score, and nothing else unless given. */
export const check = (id: string, passed: boolean, fields: Partial<CaseResult> = {}): CaseResult => ({
  id,
  passed,
  score: passed ? 1 : 0,
  input_summary: '',
  expected_summary: '',
  actual_summary: '',
  error: null,
  execution_time_ms: 0,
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

/** The time stamp `second` seconds (0 to 9) after the fixtures' episodes start. */
export const at = (second: number) => `2026-10-01T12:00:0${second}Z`;

/** The messages of a step that came from the one reply `content`. */
export const reply = (content: string): TraceMessage[] => [
  { role: 'assistant', content, token_ids: null, logprobs: null },
];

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
  usage: null,
  cost_usd: null,
  ...fields,
});

/**
 * A desktop episode of trace `traceId`, every frame with a screenshot: a click, typed text, a key
 * chord, a drag, a scroll, then done. One reply each, two seconds apart.
 */
export const screenSteps = (traceId: string): TraceStep[] =>
  [
    action({ action_type: 'click', x: 407, y: 179 }),
    action({ action_type: 'type', content: 'Groceries' }),
    action({ action_type: 'key', content: 'ctrl+a' }),
    action({ action_type: 'drag', x: 120, y: 300, to_x: 480, to_y: 340 }),
    action({ action_type: 'scroll', content: 'down', amount: 3, x: 512, y: 400 }),
    action({ action_type: 'done' }),
  ].map((taken, position) =>
    step(position + 1, {
      action: taken,
      messages: reply(`Reply ${position + 1}.`),
      observation: { ...shot(traceId, position + 1), done: taken.action_type === 'done' },
      timestamp: `2026-10-01T12:00:${String(1 + position * 2).padStart(2, '0')}Z`,
      duration_ms: 500,
      exit_code: null,
    }),
  );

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
    messages: reply('Revising the plan.'),
    observation: { content: '', step: 3, done: false, screenshot: null, metadata: null },
    exit_code: null,
  }),
  step(4, {
    action: action({ action_type: 'done' }),
    messages: reply('done'),
    observation: { content: '', step: 4, done: true, screenshot: null, metadata: null },
    exit_code: null,
  }),
];

/** Actions of 500ms, 2s and 1s, each some seconds after the one before. */
export const TIMED: TraceStep[] = [
  step(1, { timestamp: at(1), duration_ms: 500 }),
  step(2, { timestamp: at(4), duration_ms: 2000 }),
  step(3, { timestamp: at(7), duration_ms: 1000 }),
];

export const row = (id: string, fields: Partial<TraceRow> = {}): TraceRow => ({
  id,
  environment: 'write_notes',
  // As the server titles a run of no registered environment: by its recorded name.
  title: fields.environment === undefined ? 'write_notes' : (fields.environment ?? ''),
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

/** A page of the trace list holding `traces`, with no more of them elsewhere unless `fields` says so. */
export const tracePage = (traces: TraceRow[], fields: Partial<TracePage> = {}): TracePage => ({
  traces,
  total: traces.length,
  facets: { environments: [], agents: [], models: [] },
  conflicts: [],
  unreadable: [],
  unreadable_files: 0,
  ...fields,
});

/** Step indexes by model turn, as the server groups them: a step without messages continues the turn before it. */
function turnsOf(steps: TraceStep[]): number[][] {
  const turns: number[][] = [];
  for (const item of steps) {
    const first = turns.at(-1)?.[0];
    const continues = first !== undefined && !item.messages.length && steps[first - 1].messages.length > 0;
    if (continues) turns.at(-1)?.push(item.index);
    else turns.push([item.index]);
  }
  return turns;
}

export function detail(id: string, fields: Partial<TraceRow> = {}, steps = STEPS): TraceDetail {
  const listed = row(id, fields);
  const scored = listed.status === 'complete';
  return {
    ...listed,
    prior_grades: [],
    unreadable: [],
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
          : // As the server builds a result no verifier ran for: placeholders, and no time taken.
            result({
              score: 0,
              passed: false,
              exit_code: 1,
              execution_time_ms: 0,
              sandbox_id: 'none',
              error_type: listed.error_type,
              output: 'Not graded: model unreachable',
              has_verdict: false,
            })
        : null,
      prior_results: [],
      error: listed.error,
      finished_at: listed.finished_at,
      turns: turnsOf(steps),
      status: listed.status,
      has_verdict: listed.has_verdict,
      unattached_messages: [],
      unattached_usage: null,
      unattached_cost_usd: null,
      usage_complete: true,
      usage: null,
      cost_usd: null,
    },
  };
}

/** A desktop trace: a click, typed text, a key chord, a drag, a scroll, then done, with a screenshot on every frame. */
export function cua(fields: Partial<TraceRow> = {}, steps: TraceStep[] = screenSteps('cua')): TraceDetail {
  const trace = detail('cua', fields, steps);
  trace.trace.initial_observation = shot('cua', 0);
  return trace;
}

/** What a trace check found: a test file deleted at step 2, unless `fields` says otherwise. */
export const finding = (fields: Partial<TraceFinding> = {}): TraceFinding => ({
  check: 'grader_tampering',
  severity: 'high',
  step: 2,
  message: 'Deleted tests/test_app.py (test files the grading may run).',
  evidence: 'rm -f tests/test_app.py',
  ...fields,
});
