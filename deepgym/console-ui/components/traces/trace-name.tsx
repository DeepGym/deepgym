import { CopyButton } from '@/components/ui/copy-button';
import { RowControl } from '@/components/ui/data-table';
import { NameLine } from '@/components/ui/name-column';
import { shortId } from '@/lib/trace';
import type { TraceRow } from '@/lib/types';

/** A dotted Python path: how an agent recorded by its class is named. */
const CLASS_PATH = /^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+$/;
/** An id where a name was expected: a UUID, or a run of 32 or more hex digits. */
const RAW_ID = /^(?:[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}|[0-9a-f]{32,})$/i;

/**
 * The run's environment by the title the server gives it, or null when it has none. The server
 * falls back to the name the trace recorded, which can be an id: that is never shown as a name.
 */
const environmentName = (title: string): string | null => (title && !RAW_ID.test(title) ? title : null);

/** A trace by name, as its page and its card call it. */
interface TraceTitle {
  /**
   * What ran it: the model, or the agent when no model did. An agent recorded as a class path goes
   * by its class alone; Provenance and the Info tab have the path.
   */
  runner: string;
  /** Where it ran (`environmentName`). */
  environment: string;
}

export function traceTitle({ model, agent, title }: Pick<TraceRow, 'model' | 'agent' | 'title'>): TraceTitle {
  return {
    runner: model || (CLASS_PATH.test(agent) ? agent.slice(agent.lastIndexOf('.') + 1) : agent) || 'Trace',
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
