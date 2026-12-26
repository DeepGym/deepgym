/** Wire types of the console API (mirrors src/deepgym/console/schemas.py). */

export type JsonValue = string | number | boolean | null | JsonValue[] | { [key: string]: JsonValue };

export const ENV_KINDS = ['single-turn', 'multi-turn', 'computer-use'] as const;
export type EnvKind = (typeof ENV_KINDS)[number];

export interface EnvironmentSummary {
  id: string;
  name: string;
  kind: EnvKind;
  type: string;
  difficulty: string;
  domain: string;
  family: string;
  tags: string[];
  variants: number;
}

export interface EnvironmentDetail extends EnvironmentSummary {
  variant: number;
  task: string;
  /** A multi-turn or computer-use env's final verifier. */
  verifier: string;
  /** A single-turn env's reference solution. */
  reference: string | null;
  /** A multi-turn or computer-use env's scripted episode that should score 1.0. */
  reference_actions: Action[] | null;
  /** Action types a multi-turn or computer-use env's agent may take; empty for single-turn. */
  allowed_actions: string[];
  /** A multi-turn or computer-use env's step limit; null without one, and for single-turn. */
  max_steps: number | null;
  metadata: Record<string, unknown>;
}

export const RUN_MODES = ['local', 'docker', 'apple', 'daytona', 'modal', 'e2b', 'auto'] as const;
export type RunMode = (typeof RUN_MODES)[number];
/** Where a run can execute: every mode but the one that picks among the others. */
export const RUN_PROVIDERS = RUN_MODES.filter((mode) => mode !== 'auto');
export type RunStatus = 'queued' | 'running' | 'completed' | 'failed';

export interface CaseResult {
  id: string;
  passed: boolean;
  score: number;
  input_summary: string;
  expected_summary: string;
  actual_summary: string;
  error: string | null;
  execution_time_ms: number;
}

export interface RunResult {
  score: number;
  passed: boolean;
  output: string;
  stderr: string;
  exit_code: number;
  execution_time_ms: number;
  sandbox_id: string;
  reward_components: Record<string, number> | null;
  metrics: Record<string, JsonValue> | null;
  seed: number | null;
  /** Whether execution was cut short. */
  truncated: boolean;
  error_type: string | null;
  cases: CaseResult[] | null;
  /** How a local run isolated the solution; null in a sandbox provider. */
  isolation: 'macos' | 'bwrap' | 'none' | null;
  /**
   * False when the verifier or sandbox failed instead of judging. `score` and `passed` are then
   * a placeholder 0 and false, and are never shown as a grade.
   */
  has_verdict: boolean;
}

export interface RunSummary {
  id: string;
  group_id: string;
  environment: string;
  mode: RunMode;
  provider: string;
  reference: boolean;
  status: RunStatus;
  /** Null without a verdict, never 0. */
  score: number | null;
  passed: boolean | null;
  /**
   * Whether a verifier judged the run: false once it finished without a verdict (`error_type`
   * says why), null while it is queued or running.
   */
  has_verdict: boolean | null;
  error_type: string | null;
  duration_ms: number | null;
  created_at: string;
  finished_at: string | null;
  /** Hash of the environment definition the run was judged against; null on runs stored before it was kept. */
  environment_sha256: string | null;
}

/** Provider-reported tokens in disjoint categories (src/deepgym/traces/schema.py). */
export interface Usage {
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens: number;
  /** The part of `output_tokens` reported as reasoning, not a category of its own; null when unknown. */
  reasoning_tokens: number | null;
}

/**
 * Token and cost totals of whatever carries them. The job and leaderboard routes do not send
 * these yet, so each is optional: a missing one reads as "not recorded", never as zero.
 */
export interface Spend {
  usage?: Usage | null;
  cost_usd?: number | null;
  /** False when some part has no usage recorded, so the totals are a lower bound. */
  usage_complete?: boolean;
}

export interface RunPage {
  /** Newest first. */
  runs: RunSummary[];
  /** Matching runs across every page. */
  total: number;
}

/** The runs started together: an eval, as listed to pick one. */
export interface RunGroup {
  group_id: string;
  /** When it was started: the earliest `created_at` of its runs. */
  created_at: string;
  run_count: number;
  /** Its distinct environments, by name. */
  environments: string[];
}

export interface RunGroupPage {
  /** Newest first. */
  groups: RunGroup[];
  /** Groups across every page. */
  total: number;
}

export interface RunDetail extends RunSummary {
  solution: string;
  error: string | null;
  result: RunResult | null;
}

/** How a compared task moved from A to B (src/deepgym/compare.py); mixed when a side solved only some attempts. */
export type CompareFlip = 'improved' | 'regressed' | 'both_solved' | 'both_failed' | 'mixed';
/**
 * Whether a task entered the comparison. Uncomparable: every attempt on a side has no verdict.
 * Changed: the environment hash differs between the sides. Ambiguous: a side ran several hashes.
 */
export type CompareTaskStatus = 'compared' | 'only_a' | 'only_b' | 'uncomparable' | 'changed' | 'ambiguous';

/** One side's attempts at one task; an attempt with no verdict is counted apart, never as a fail. */
export interface CompareTaskSide {
  /** Attempts with a verdict. */
  attempts: number;
  solved: number;
  no_verdict: number;
  /** `solved / attempts`; null without a judged attempt. */
  solve_rate: number | null;
  /** Mean score of the judged attempts; null without one. */
  mean_score: number | null;
}

/** One task on both sides. Flip and deltas are null unless the task was compared. */
export interface CompareTask {
  /** The environment name. */
  key: string;
  status: CompareTaskStatus;
  /** Null when the task is not on that side. */
  a: CompareTaskSide | null;
  b: CompareTaskSide | null;
  flip: CompareFlip | null;
  /** B's solve rate minus A's. */
  delta: number | null;
  /** B's mean score minus A's. */
  score_delta: number | null;
}

/** Mean pass@k over the compared tasks, keyed by k (src/deepgym/passk.py). */
export interface PassKSummary {
  pass_at_k: Record<string, number>;
}

export interface CompareSide {
  /** Every attempt on this side, with a verdict or not. */
  attempts: number;
  /** Attempts without a verdict, per error type. */
  no_verdict: Record<string, number>;
  /** Null without a compared task. */
  passk: PassKSummary | null;
}

/** Exact two-sided paired test of whether B solves the compared tasks more or less than A. */
export interface CompareSignificance {
  /** Compared tasks where B's solve rate is higher than A's. */
  b_better: number;
  a_better: number;
  ties: number;
  p_value: number;
}

/** Run group B against run group A, task by task and overall (`GET /runs/compare?a=&b=`). */
export interface CompareReport {
  /** Every task on either side, by key. */
  tasks: CompareTask[];
  compared: number;
  only_a: string[];
  only_b: string[];
  /** On both sides, but every attempt on one side has no verdict. */
  uncomparable: string[];
  /** On both sides, but the environment hash differs between them. */
  changed: string[];
  /** On both sides, but one side's attempts ran against more than one environment hash. */
  ambiguous: string[];
  /** Compared tasks where some attempt had no environment hash, so a change cannot be ruled out. */
  unverified: string[];
  flips: Record<CompareFlip, number>;
  a: CompareSide;
  b: CompareSide;
  /** Null without a compared task. */
  significance: CompareSignificance | null;
}

export interface Action {
  action_type: string;
  content: string;
  x: number | null;
  y: number | null;
  to_x: number | null;
  to_y: number | null;
  path: string | null;
  amount: number;
  /** Nested CLI stdout events, recorded once after a cli action ran. */
  events: Record<string, JsonValue>[];
  /** The declared tool a tool action calls, and its arguments. */
  tool: string | null;
  arguments: Record<string, JsonValue>;
}

export interface Frame {
  index: number;
  content: string;
  done: boolean;
  metadata: Record<string, unknown> | null;
  action: Action | null;
  reward: number | null;
  has_screenshot: boolean;
}

export interface EpisodeSummary {
  id: string;
  environment: string;
  steps: number;
  /** Null when no step verifier graded the steps: there is no step reward to add up, never a 0. */
  total_reward: number | null;
  /** Null when recorded without a result, or its result has no verdict. */
  score: number | null;
  passed: boolean | null;
  /** False when the verifier or sandbox failed instead of judging; null when recorded without a result. */
  has_verdict: boolean | null;
  /** Always set when there is no verdict. */
  error_type: string | null;
  created_at: string;
}

export interface EpisodePage {
  /** Newest first. */
  episodes: EpisodeSummary[];
  /** Matching episodes across every page. */
  total: number;
  /** Every named environment with recorded episodes, whatever the filters. */
  environments: string[];
}

/** The verdicts the episode list filters by: it holds only episodes judged on the model's own output. */
export const EPISODE_VERDICTS = ['passed', 'failed'] as const;

export interface EpisodeDetail extends EpisodeSummary {
  frames: Frame[];
  result: RunResult | null;
  /** The trace it was recorded from; null for an episode recorded from a bare trajectory. */
  trace: Trace | null;
}

export interface RunningSandbox {
  id: string;
  image: string;
  state: string;
  started: string;
}

export interface ProviderSandboxes {
  provider: 'apple' | 'docker';
  available: boolean;
  error: string | null;
  sandboxes: RunningSandbox[];
}

/** A `deepgym qa` verdict: inconclusive means a check ran but couldn't decide; skip is neutral, never a pass. */
export type QAStatus = 'pass' | 'fail' | 'inconclusive' | 'skip';

export interface QACheck {
  name: string;
  status: QAStatus;
  /** True only when status is "pass". */
  passed: boolean;
  details: string;
  /**
   * True on the controls check that reports no shortcut coverage: the attacks were skipped and no
   * control that must earn nothing ran in their place. False on every other check and on a report
   * saved before the gate marked it; absent reads as false.
   */
  no_shortcut_control?: boolean;
  /**
   * Why an inconclusive check could not decide, without what its runs printed, which `details`
   * hold. Null where the gate wrote none; absent on a report saved before the gate wrote any.
   */
  reason?: string | null;
  /** The score the check's control run earned. Not sent yet: absent reads as unknown, never parsed from `details`. */
  score?: number | null;
  /** The trace of the check's control run. Not sent yet. */
  trace_id?: string | null;
}

/** One environment's `deepgym qa` verdict (src/deepgym/qa/report.py); "skip" means it can't be checked. */
export interface QAReport {
  environment: string;
  status: QAStatus;
  /** True only when status is "pass". */
  passed: boolean;
  checks: QACheck[];
  /**
   * Names of the checks that did not run: the skipped ones of `checks`, and the mutation check if
   * nobody asked for it or QA ended before it, which `checks` then does not hold. Absent on a build's gate.
   */
  not_run?: string[];
  created_at: string;
  /**
   * The last run of QA, if only the sandbox provider kept it from deciding. It is the report's own
   * run, at `created_at`, or another, which left this report in place. Absent on a report from
   * before the field.
   */
  outage?: { at: string; why: string } | null;
}

/**
 * Plain words for the names records carry, from the library's own constants (`GET /api/glossary`):
 * the parts the UI reads. The route also sends `terminations`, words for why an agent stopped.
 */
export interface Glossary {
  /**
   * By error type: `verdict` for a record that has one, `no_verdict` for one that has none.
   * `verdict` is null for every type but a model fault. A type not listed is a verifier's own.
   */
  error_types: Record<string, { verdict: string | null; no_verdict: string }>;
  /** What each QA check shows, by name, as a lower-case phrase. */
  checks: Record<string, string>;
}

/** A check of the trace audit, the page's name for the per-trace checks (src/deepgym/qa/trace_checks.py). */
export type TraceCheck =
  | 'grader_tampering'
  | 'faked_verdict'
  | 'suspicious_success'
  | 'no_verdict'
  | 'truncation';

/** high: almost surely aimed at the grader; medium: worth a look; info: an explanation. */
export type FindingSeverity = 'high' | 'medium' | 'info';

export interface TraceFinding {
  check: TraceCheck;
  severity: FindingSeverity;
  /** The step it cites (TraceStep.index, 1-based); null for the episode as a whole. */
  step: number | null;
  message: string;
  /** The exact text it rests on, in full. */
  evidence: string;
}

export interface TraceQA {
  trace_id: string;
  /** Every check that ran, whether it found anything or not. */
  checks: TraceCheck[];
  /** Most severe first, then by step. */
  findings: TraceFinding[];
}

export interface RunTotals {
  runs: number;
  finished: number;
  passed: number;
  /** Runs with an error_type. */
  errors: number;
  /** The same as `judged_mean_score`: a run without a verdict is left out, never counted as 0. */
  mean_score: number | null;
  mean_duration_ms: number | null;
  /** Finished runs with a verdict. */
  judged_count: number;
  /** Finished runs without a verdict: they raised, were interrupted, or nothing judged them. */
  no_verdict_count: number;
  /** Mean score of the judged runs only. */
  judged_mean_score: number | null;
}

export interface EnvironmentStats extends RunTotals {
  environment: string;
}

/** How many runs, or episodes of a job, ended with one error type. */
export interface ErrorTypeCount {
  error_type: string;
  count: number;
}

/** Aggregates of the runs started in the last `hours` (all runs when null). */
export interface RunStats {
  hours: number | null;
  current: RunTotals;
  /** The window of the same length just before, for deltas. */
  previous: RunTotals | null;
  /** Finished runs per score tenth, 0.0-0.1 ... 0.9-1.0. */
  score_bins: number[];
  /** Most common first. */
  error_types: ErrorTypeCount[];
  environments: EnvironmentStats[];
}

/** Who made attempts: an agent and model from trace provenance, or the console's reference or pasted solutions. */
export interface Solver {
  kind: 'model' | 'reference' | 'pasted';
  agent: string | null;
  model: string | null;
  /** Unique among a leaderboard's rows. */
  id: string;
}

/** The unbiased pass@k estimate (Chen et al., 2021), averaged over environments. */
export interface PassAtK {
  k: number;
  /** Mean over the environments with at least k judged attempts; null if none has. */
  value: number | null;
  /** Environments with at least k judged attempts, the ones `value` averages. */
  environments: number;
}

/** Totals over attempts; an attempt without a verdict is counted, never scored. */
export interface AttemptTotals {
  attempts: number;
  /** Attempts the verifier judged. */
  judged: number;
  /** Judged attempts that passed. */
  passed: number;
  /** Mean score of the judged attempts only. */
  mean_score: number | null;
  /** Mean steps of the traced attempts; null for console runs. */
  mean_steps: number | null;
  /** Mean cost of the traced attempts with recorded usage. Not sent yet: absent reads as not recorded. */
  mean_cost_usd?: number | null;
  /** pass@1, pass@3, pass@5 and pass@10. */
  pass_at: PassAtK[];
  /** Attempts the verifier or sandbox failed to judge, or that were never scored. */
  no_verdict: number;
  no_verdict_rate: number | null;
}

export interface EnvironmentTotals {
  environment: string;
  totals: AttemptTotals;
}

export interface LeaderboardRow {
  solver: Solver;
  totals: AttemptTotals;
  /** Environments of the set it attempted. */
  environments_covered: number;
  /** Every environment of the set, in its order. */
  environments: EnvironmentTotals[];
}

/** Solvers ranked by mean score, those without one last. */
export interface Leaderboard {
  rows: LeaderboardRow[];
  /** Trace files left out because they could not be read. */
  unreadable_traces: number;
}

export interface TaskSet {
  id: string;
  name: string;
  description: string;
  /** Registry environment ids, in the set's order. */
  environments: string[];
  created_at: string;
  updated_at: string;
}

/** The task set a Harbor import created, and the task folders it left out. */
export interface HarborImport {
  taskset: TaskSet;
  /** Folders that are not valid Harbor tasks, in path order. */
  invalid: { folder: string; error: string }[];
}

export interface TaskSetSummary extends TaskSet {
  attempts: number;
  /** The model (never a reference or pasted solution) with the highest mean score. */
  best_model: Solver | null;
  best_mean_score: number | null;
}

export interface TaskSetPage {
  /** Most recently updated first. */
  tasksets: TaskSetSummary[];
  total: number;
}

/** One environment of a task set across every solver. */
export interface TaskStats {
  environment: string;
  totals: AttemptTotals;
  /** Judged attempts per score tenth, 0.0-0.1 ... 0.9-1.0. */
  score_bins: number[];
  /** When the latest attempt started. */
  last_attempt_at: string | null;
  /** Share of the judged attempts that passed. */
  pass_rate: number | null;
}

export interface TaskSetTasks {
  environments: TaskStats[];
  unreadable_traces: number;
}

export type AgentKind =
  | 'anthropic-completion'
  | 'openai-completion'
  | 'anthropic-tool'
  | 'openai-tool'
  | 'claude-code'
  | 'codex'
  | 'anthropic-computer'
  | 'openai-computer';
export type ModelProvider = 'anthropic' | 'openai';
/** Cancelling: a cancelled job whose started episodes are still finishing. */
export type JobStatus = 'queued' | 'running' | 'cancelling' | 'cancelled' | 'completed';
export type EpisodeStatus = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
/** Why an agent stopped (src/deepgym/agents/base.py). */
export type TerminationReason =
  | 'completed'
  | 'turn_budget'
  | 'time_budget'
  | 'cost_budget'
  | 'session_done'
  | 'refusal'
  | 'safety_check'
  | 'error'
  | 'provider_error'
  | 'setup_error'
  | 'output_limit'
  | 'model_mismatch'
  | 'token_limit';

export interface JobCreate {
  name: string;
  environments: string[];
  agent: AgentKind;
  model: string;
  repeats: number;
  mode: RunMode;
  /** CLI agents only, and required for them. */
  max_seconds: number | null;
  /** CLI agents either receive a key or make their model calls through the host. */
  allow_model_credentials: boolean;
  host_relay?: boolean;
}

export interface JobTotals extends Spend {
  episode_count: number;
  /** Completed or failed. */
  finished: number;
  running: number;
  queued: number;
  cancelled: number;
  /** Finished with a verdict. */
  judged: number;
  passed: number;
  /** Finished without a verdict: the provider, sandbox or setup failed, or nothing could judge. */
  no_verdict: number;
  /** Judged, not passed, with a score above 0. An older server leaves it out: absent reads as unknown, never as 0. */
  partial?: number;
  /** Episodes without a verdict, per error type, most frequent first. An older server leaves it out. */
  no_verdict_reasons?: ErrorTypeCount[];
  /** Mean score of the judged episodes. */
  mean_score: number | null;
  /** Share of the judged episodes that passed. */
  pass_at_1: number | null;
}

export interface JobSummary extends JobTotals {
  id: string;
  name: string;
  environments: string[];
  agent: AgentKind;
  model: string;
  repeats: number;
  mode: RunMode;
  provider: string;
  max_seconds: number | null;
  created_at: string;
  cancelled_at: string | null;
  status: JobStatus;
}

export interface JobPage {
  /** Newest first. */
  jobs: JobSummary[];
  /** Jobs across every page. */
  total: number;
}

export interface JobEpisode extends Spend {
  environment: string;
  repeat: number;
  /** Steps the agent took. Not sent yet: absent reads as not recorded. */
  steps?: number | null;
  status: EpisodeStatus;
  trace_id: string | null;
  termination: TerminationReason | null;
  score: number | null;
  passed: boolean | null;
  error_type: string | null;
  error: string | null;
  duration_ms: number | null;
  started_at: string | null;
  finished_at: string | null;
  /** Null until the episode finished. */
  has_verdict: boolean | null;
}

export interface JobEnvironmentStats extends JobTotals {
  environment: string;
}

export interface JobDetail extends JobSummary {
  /** Environment then repeat order. */
  episodes: JobEpisode[];
  /** In the job's environment order. */
  environment_stats: JobEnvironmentStats[];
}

export interface ProviderStatus {
  provider: ModelProvider;
  env_var: string;
  key_set: boolean;
}

export interface AgentOption {
  kind: AgentKind;
  label: string;
  provider: ModelProvider;
  env_kind: EnvKind;
  /** Needs max_seconds and a credential choice. */
  cli: boolean;
  /** Why it can't run on this machine; null when it can. */
  unavailable: string | null;
}

export interface JobProviders {
  providers: ProviderStatus[];
  agents: AgentOption[];
}

export type TraceStatus = 'complete' | 'incomplete';
export type TraceVerdict = 'pass' | 'fail' | 'no_verdict';

/** What an action produced (src/deepgym/models.py Observation). */
export interface Observation {
  content: string;
  step: number;
  done: boolean;
  /** URL of its PNG screenshot in a trace detail, or null without one. */
  screenshot: string | null;
  metadata: Record<string, JsonValue> | null;
}

export interface TraceMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string;
  token_ids: number[] | null;
  logprobs: number[] | null;
  /** The recorder's own name for the weights that wrote the message; null when not recorded. */
  weight_version?: string | null;
}

export interface TraceStep {
  /** 1-based, counting rejected actions. */
  index: number;
  action: Action;
  /** Messages new at this step, ending with the reply that produced the action; empty for later actions of one reply. */
  messages: TraceMessage[];
  observation: Observation | null;
  /** False if the session rejected the action. */
  applied: boolean;
  /** Step verifier score; null without one, when the step failed, or when it gave no verdict. */
  reward: number | null;
  step_verifier: Record<string, JsonValue> | null;
  error: string | null;
  timestamp: string;
  duration_ms: number;
  exit_code: number | null;
  /** Tokens of the model calls since the previous step; null when not reported, and on later actions of one reply. */
  usage: Usage | null;
  /** What that usage cost; null without caller-supplied rates, never a guessed price. */
  cost_usd: number | null;
}

export interface AgentMeta {
  name: string;
  version: string | null;
  model: string | null;
  /** Models the agent's CLI named as the authors of its replies; absent before schema 1.3. */
  served_models?: string[];
  sampling: Record<string, string | number | boolean | null>;
}

export interface EnvFingerprint {
  name: string | null;
  variant: number | null;
  seed: number | null;
  environment_sha256: string;
  task_sha256: string;
  verifier_sha256: string;
  step_verifier_sha256: string | null;
  reference_sha256: string | null;
  image: string | null;
  image_digest: string | null;
  digest_unavailable: string | null;
  snapshot: string | null;
}

export interface Provenance {
  env: EnvFingerprint;
  agent: AgentMeta;
  provider: string;
  deepgym_version: string;
  deepgym_commit: string | null;
  deepgym_dirty: boolean | null;
  started_at: string;
}

/** A file a desktop episode left changed on disk (src/deepgym/file_listing.py ChangedFile). */
export interface FileChange {
  path: string;
  change: 'created' | 'changed' | 'deleted';
  /** Null for a deleted file. */
  size_bytes: number | null;
}

/** A recorded episode (src/deepgym/traces/schema.py Trace). */
export interface Trace {
  schema_version: string;
  trace_id: string;
  task: string;
  provenance: Provenance;
  initial_observation: Observation | null;
  steps: TraceStep[];
  /** The verdict: the final verifier's last result; null if never scored. */
  result: RunResult | null;
  /** Earlier grades of the same final state, oldest first. */
  prior_results: RunResult[];
  error: string | null;
  finished_at: string | null;
  /** Step indexes by model turn: the actions one reply produced. */
  turns: number[][];
  status: TraceStatus;
  has_verdict: boolean;
  /** Model messages no step followed, after the last step's: a closing answer, a refusal, a cut reply. */
  unattached_messages: TraceMessage[];
  /**
   * The files a desktop episode left created, changed or deleted on disk between setup and its
   * first scoring, by path; [] when none, null when they were not compared (not a desktop
   * episode, never scored, a trace before schema 1.7, or a failed listing). No contents.
   */
  files_changed: FileChange[] | null;
  /** Why the files could not be listed; null when no listing failed. */
  files_unlisted: string | null;
  /** Tokens of model calls that led to no action, so are on no step; null when there were none. */
  unattached_usage: Usage | null;
  unattached_cost_usd: number | null;
  /** False when some model call reported no usage or part of it: token totals are then a lower bound. */
  usage_complete: boolean;
  /** Tokens of the whole episode; null when none were reported, so unknown never reads as 0. */
  usage: Usage | null;
  /** Cost of that usage; null without usage, when a part has no cost, or when usage is incomplete. */
  cost_usd: number | null;
}

/** A score and pass, only with a verdict. */
export interface Grade {
  has_verdict: boolean;
  score: number | null;
  passed: boolean | null;
  /** Always set when a scored episode has no verdict. */
  error_type: string | null;
}

export interface TraceRow extends Grade {
  /** The trace id. */
  id: string;
  environment: string | null;
  /**
   * The run's title, for people: the registered environment's name, else the name given to the
   * console episode recorded from the trace, else `environment` (which can be an id), or ''.
   */
  title: string;
  agent: string;
  model: string | null;
  provider: string;
  status: TraceStatus;
  verdict: TraceVerdict;
  /** What ended the episode early, if anything did. */
  error: string | null;
  steps: number;
  /** Null until the episode ends. */
  duration_ms: number | null;
  started_at: string;
  finished_at: string | null;
}

/** A trace id whose stored copies do not read as one trace, so the server lists none of them. */
export interface TraceConflict {
  trace_id: string;
  reason: 'copies_disagree' | 'case_collision';
  /** The console episodes holding its copies; none when only a trace file holds it. */
  episodes: string[];
  /** Why it is left out, as a sentence to show. */
  detail: string;
}

/** One page of `/api/traces`: the traces of the console database and of the trace files, as one list. */
export interface TracePage {
  /** Newest first. */
  traces: TraceRow[];
  /** Matching traces across every page. */
  total: number;
  /** Every value each filter can take, across all traces. */
  facets: { environments: string[]; agents: string[]; models: string[] };
  /** Ids left out of the traces, the total, the facets and the filters. */
  conflicts: TraceConflict[];
  /** Console episodes whose stored copy of a trace could not be read; the trace is listed only if another copy reads. */
  unreadable: string[];
  /** Trace files that could not be read, so are not listed. */
  unreadable_files: number;
}

/** One page of the older `/api/trace-files`: the trace files alone, without what the console database holds. */
export interface TraceFilePage extends Pick<TracePage, 'traces' | 'total' | 'facets'> {
  /** Trace files that could not be read, so are not listed. */
  unreadable: number;
}

/** One attempt at an environment: a model's trace, or a run of the reference or a pasted solution. */
export interface AttemptRow {
  /** A list key only: a row opens by `trace_id` or `run_id`. */
  id: string;
  /** `model` for every trace, `reference` or `pasted` for a solution run. */
  solver: Solver;
  /** The name the attempt recorded; null when a trace has none. Filters and links key on it. */
  environment: string | null;
  /** The run's name for people: the registered gym's name, else the recorded one; '' without either. */
  title: string;
  /** A trace is `completed` once its episode has a final result, `incomplete` before. */
  status: 'queued' | 'running' | 'completed' | 'failed' | 'incomplete';
  /** Where it ran: the provider a trace's provenance names, or a solution run's sandbox provider. */
  provider: string;
  verdict: TraceVerdict;
  /** False while a solution run is queued or running, and when nothing judged the attempt. */
  has_verdict: boolean;
  score: number | null;
  passed: boolean | null;
  error_type: string | null;
  /** Null for a solution run. */
  steps: number | null;
  duration_ms: number | null;
  /** A solution run's is when it was queued. */
  started_at: string;
  trace_id: string | null;
  run_id: string | null;
  /** A solution run's eval group; null for a trace. */
  group_id: string | null;
}

/**
 * `GET /api/attempts`: a page of attempts, newest first, with the stored traces it left out as
 * `/api/traces` says them (the API also sends the facets).
 */
export interface AttemptPage extends Pick<TracePage, 'conflicts' | 'unreadable' | 'unreadable_files'> {
  attempts: AttemptRow[];
  /** Matching attempts across every page. */
  total: number;
  /** The attempts of each solver kind under every filter but the kind. */
  counts: Record<Solver['kind'], number>;
}

/** One turn of a CLI run, read from its step's events (src/deepgym/traces/cli_turns.py CliTurn). */
export interface CliTurn {
  /** said: a message the model wrote; thought: its thinking; call: a tool call; reply: the final reply, last. */
  kind: 'said' | 'thought' | 'call' | 'reply';
  /** What the model said or thought; '' for a call. */
  text: string;
  /** The tool a call called, as the CLI names it (Bash, Read, command_execution); null for any other turn. */
  tool: string | null;
  /** What a call was given, as recorded; null for any other turn. */
  input: Record<string, JsonValue> | null;
  /** What came back from a call, whole; null when nothing did. */
  output: string | null;
  /** Whether a call came back: false when the run ended first. */
  returned: boolean;
  /** Whether the CLI said the call failed: a tool error, a failed status or a non-zero exit code. */
  failed: boolean;
  /** A Codex command's exit code; null for any other call. */
  exit_code: number | null;
}

export interface TraceDetail extends TraceRow {
  /** The whole trace, screenshots replaced by their URLs. */
  trace: Trace;
  /** The steps the page lists for a trace whose every step is a CLI run: its turns, in order; null for any other trace. */
  cli_turns: CliTurn[] | null;
  /** The trace's prior_results as graded, oldest first. */
  prior_grades: Grade[];
  /** Console episodes holding a copy of it that could not be read; the copies that read are merged without them. */
  unreadable: string[];
}
