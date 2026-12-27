import { Badge, type BadgeTone } from '@/components/affect/badge-clean';
import { statusLabel } from './build';
import type { BuildStatus } from './types';

interface Look {
  tone: BadgeTone;
  /** A pulsing dot while the build is still going. */
  live?: boolean;
}

/**
 * Green and red are the gate's own verdicts, and an undecided gate is amber, as every QA verdict
 * is painted. A gate that never ran, a crash or a stop left no verdict, so each is neutral. Every
 * status this page knows has a look; one it does not know has none.
 */
const LOOK: Record<string, Look | undefined> = {
  running: { tone: 'info', live: true },
  gate_passed: { tone: 'success' },
  gate_failed: { tone: 'danger' },
  gate_inconclusive: { tone: 'warning' },
  gate_not_run: { tone: 'neutral' },
  agent_crashed: { tone: 'neutral' },
  agent_stopped: { tone: 'neutral' },
  interrupted: { tone: 'neutral' },
} satisfies Record<BuildStatus, Look>;

/** A build's status as the one status badge; a status this page does not know is shown as sent. */
export function BuildStatusBadge({ status }: { status: string }) {
  const look = LOOK[status];
  return (
    <Badge tone={look?.tone} live={look?.live}>
      {statusLabel(status)}
    </Badge>
  );
}
