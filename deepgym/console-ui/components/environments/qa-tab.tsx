import { gateVerdict, reportHref } from '@/components/qa/gate';
import { GateRows } from '@/components/qa/gate-rows';
import { Headline } from '@/components/qa/report-line';
import { Card } from '@/components/ui/card';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { LoadError } from '@/components/ui/not-loaded';
import { QAStatusBadge } from '@/components/ui/status-badge';
import { TextLink } from '@/components/ui/text-link';
import { timeAgo } from '@/lib/format';
import { isHarborTask } from '@/lib/harbor';
import type { EnvironmentDetail, QAReport } from '@/lib/types';

interface QATabProps {
  env: EnvironmentDetail;
  /** Null without a report; undefined while loading or after it failed. */
  report: QAReport | null | undefined;
  /** Why the QA reports could not be loaded. */
  error: string | undefined;
}

/**
 * The command that checks `env`, with the mode it needs where the default, this machine, cannot run
 * it. E2B builds a Harbor task's image. Daytona has a computer-use gym's desktop, Linux or Windows.
 */
function qaCommand(env: EnvironmentDetail): string {
  if (isHarborTask(env)) return `deepgym qa ${env.id} --mode e2b`;
  return env.kind === 'computer-use' ? `deepgym qa ${env.id} --mode daytona` : `deepgym qa ${env.id}`;
}

/**
 * The QA gate tab: the newest report's verdict in one line, its gate rows, and the way to the
 * report's own page with every check; or the one command that writes a report.
 */
export function QATab({ env, report, error }: QATabProps) {
  if (error) return <LoadError what="QA reports" error={error} />;
  if (report === undefined) return <Loading label="Loading the QA report" />;
  if (report === null) {
    return (
      <EmptyState title="Not checked yet.">
        <span>
          Run <code className="font-mono text-text-primary">{qaCommand(env)}</code> to check that its
          reference passes and empty and shortcut answers score nothing.
        </span>
      </EmptyState>
    );
  }
  return (
    <Card flush>
      <p className="flex flex-wrap items-center gap-x-2 gap-y-1 px-4 py-3 text-body-2-regular text-text-primary">
        <QAStatusBadge status={gateVerdict(report)} />
        <span className="min-w-0 break-words">
          <Headline report={report} />
        </span>
        <span className="text-text-tertiary">checked {timeAgo(report.created_at)}</span>
        {/* The report's own name, which its page asks for: a folder's, for a gym approved as a folder. */}
        <TextLink href={reportHref(report.environment)} className="ms-auto">
          Every check
        </TextLink>
      </p>
      <GateRows report={report} />
    </Card>
  );
}
