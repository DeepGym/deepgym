/**
 * Wire types of the build routes: one build is one `deepgym build <source> --agent claude|codex`.
 * They say what the pages accept, which is more than the routes send today: a key with nothing to
 * say arrives as null or is left out, and a newer server may name an agent or a status this page
 * does not know yet. The pages show such a word as sent.
 */

import type { JsonValue, QACheck, QAStatus } from '@/lib/types';

/**
 * How `deepgym build` ended, or that it has not, in the order the list's filter offers them. The
 * codes are those of 0.8.24: a build of an earlier one can have another, which the page shows.
 * running: the agent is still writing, or the gate is still checking.
 * gate_passed, gate_failed: the gate judged the gym (the command exits 0 or 1). An error in
 * reading, copying or checking the gym the agent left is gate_failed too, with no gate report.
 * gate_inconclusive: the gate ran but could not decide, so it is neither a pass nor a failure
 * (exit 2).
 * gate_not_run: the QA runner failed before the gate reported, such as a QA backend that could
 * not start (exit 2). `error` says why, and there is no verdict.
 * agent_crashed: the agent's CLI failed, or the build did before it started one, so the gate did
 * not run (exit 2).
 * agent_stopped: the session ended without an error and left no gym to check, or several (exit 2).
 * `error` holds the agent's reason.
 * interrupted: the build was stopped (Ctrl-C, exit 130), or its record still said running after
 * its process was gone. There is no gate report.
 */
export const BUILD_STATUSES = [
  'running',
  'gate_passed',
  'gate_failed',
  'gate_inconclusive',
  'gate_not_run',
  'agent_crashed',
  'agent_stopped',
  'interrupted',
] as const;
export type BuildStatus = (typeof BUILD_STATUSES)[number];

export interface BuildSummary {
  id: string;
  /** What the gym is built from, as given to `deepgym build`: a local path or an http(s) URL. */
  source: string;
  /** The coding agent that writes the gym, as named after `--agent`: "claude" or "codex" today. */
  agent: string;
  /** False when the agent ran in the builder's own terminal, so no session was recorded. */
  headless: boolean;
  /** A `BuildStatus`, or a status this page does not know yet. */
  status: string;
  /** The gym's folder name; null until the agent has exited and left exactly one. */
  gym?: string | null;
  started_at: string;
  /** Null while it runs. */
  finished_at?: string | null;
}

export interface BuildPage {
  /** Newest first; with `?status=`, only the builds that have that status. */
  builds: BuildSummary[];
  /** The builds listed, across every page: all of them, or those with the status asked for. */
  total: number;
  /**
   * Builds per status, whatever status was asked for; a status with none is 0. A list without
   * them has no status filter.
   */
  counts?: Record<string, number>;
}

/** One stdout line of the agent CLI, exactly as it arrived. */
export type RawEvent = Record<string, JsonValue>;

interface BuildSession {
  /** The authoring trace, once the agent has exited and it was stored; null until then, and when none was. */
  trace_id: string | null;
  /** Every stdout event of the CLI, oldest first. */
  events: RawEvent[];
}

export interface BuildFile {
  /** Relative to the workspace, e.g. "envs/my_gym/verifier.py". */
  path: string;
  bytes: number;
}

export interface BuildFileContent extends BuildFile {
  /** The whole file; null when it is not text. */
  text: string | null;
}

export interface BuildGate {
  /** The gate's verdict over every check. */
  status: QAStatus;
  /**
   * Every check of the `deepgym qa` report as the QA routes send it, skipped ones included, each
   * with its score where it has one. The card groups them by the QA pages' rule.
   */
  checks: QACheck[];
  /** The backend the gate ran on, e.g. "docker" or "local". */
  mode: string;
  checked_at: string;
  /** One hash of the gym folder the gate tested; null when the gate recorded none. */
  environment_sha256?: string | null;
}

export interface BuildDetail extends BuildSummary {
  /** The command line that started it. */
  command: string;
  /** The command line that goes on with a build that ended early, null when there is none. */
  go_on_command?: string | null;
  /** Absolute path of the workspace on the machine that ran the build. */
  workspace: string;
  /**
   * The copy of the gym the gate checked, as the command prints it after "Gym:": a folder beside
   * the workspace that the agent could not write to, and the one to review and approve. Null
   * until the build has made it.
   */
  gym_path?: string | null;
  /** What the command exited with; null while it runs, or when it was not recorded. */
  exit_code?: number | null;
  /** Why there is no gate result; null when there is one, or while it runs. */
  error?: string | null;
  /**
   * What the Environments page opens this gym by; null when it cannot. Always null for now: that
   * page opens a registered name, and a delivered gym is a folder no registry holds.
   */
  environment?: string | null;
  /**
   * The recorded session of a headless build, its events as they arrive; null when the build was
   * not headless. Null from a headless build reads as no event yet.
   */
  session?: BuildSession | null;
  /** Every file the agent left in the workspace. */
  files: BuildFile[];
  /** Null until the gate has a report. */
  gate?: BuildGate | null;
}
