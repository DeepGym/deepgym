import { CopyButton } from '@/components/ui/copy-button';
import { RowControl } from '@/components/ui/data-table';
import { NameLine } from '@/components/ui/name-column';
import { shortId } from '@/lib/trace';
import type { TraceRow } from '@/lib/types';

/** A dotted Python path: how an agent recorded by its class is named. */
const CLASS_PATH = /^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+$/;
/** An id where a name was expected: a UUID, or a run of 32 or more hex digits. */
const RAW_ID = /^(?:[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}|[0-9a-f]{32,})$/i;

// ponytail: the labels of `AGENTS` in console/job_agents.py, by the class a script records and
// the kind a job records. An agent label on the server's trace row would replace this.
const LIBRARY_AGENTS = new Map([
  ['AnthropicComputerAgent', 'Anthropic computer use'],
  ['anthropic-computer', 'Anthropic computer use'],
  ['OpenAIComputerAgent', 'OpenAI computer use'],
  ['openai-computer', 'OpenAI computer use'],
  ['AnthropicToolAgent', 'Anthropic API tools'],
  ['anthropic-tool', 'Anthropic API tools'],
  ['OpenAIToolAgent', 'OpenAI API tools'],
  ['openai-tool', 'OpenAI API tools'],
  ['ClaudeCodeAgent', 'Claude Code CLI'],
  ['claude-code', 'Claude Code CLI'],
  ['claude-code-outside', 'Claude Code, outside the sandbox'], // claude_code_session.py
  ['CodexAgent', 'Codex CLI'],
  ['codex', 'Codex CLI'],
  ['anthropic-completion', 'Anthropic reply'],
  ['openai-completion', 'OpenAI reply'],
]);

/**
 * An agent in plain words: a library agent as the new job dialog names it, any other class path by
 * its class alone, and any other name as recorded. Provenance and the Info tab have the path.
 */
export function agentName(agent: string): string {
  const name = CLASS_PATH.test(agent) ? agent.slice(agent.lastIndexOf('.') + 1) : agent;
  return LIBRARY_AGENTS.get(name) ?? name;
}

/**
 * The run's environment by the title the server gives it, or null when it has none. The server
 * falls back to the name the trace recorded, which can be an id: that is never shown as a name.
 */
const environmentName = (title: string): string | null => (title && !RAW_ID.test(title) ? title : null);

/** A trace by name, as its page and its card call it. */
interface TraceTitle {
  /** What ran it: the model, or the agent (`agentName`) when no model did. */
  runner: string;
  /** Where it ran (`environmentName`). */
  environment: string;
}

export function traceTitle({ model, agent, title }: Pick<TraceRow, 'model' | 'agent' | 'title'>): TraceTitle {
  return {
    runner: model || agentName(agent) || 'Trace',
    environment: environmentName(title) ?? 'unnamed environment',
  };
}

/**
 * A trace's environment in a table row (`environmentName`), a `NameLine`. A trace with no name
 * shows the start of its id, and where nothing hovers the button beside it copies the whole of it.
 */
export function TraceNameCell({ trace }: { trace: Pick<TraceRow, 'id' | 'title'> }) {
  const name = environmentName(trace.title);
  if (name) return <NameLine text={name} className="block" />;
  return (
    <span className="inline-flex items-center gap-1 align-middle">
      <span className="font-mono" title={trace.id}>
        {shortId(trace.id)}
      </span>
      <RowControl>
        <CopyButton text={trace.id} label="Copy trace id" />
      </RowControl>
    </span>
  );
}
