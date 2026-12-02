import Link from 'next/link';
import { gateGroups, gateVerdict } from '@/components/qa/gate';
import { AllLink } from '@/components/ui/all-link';
import { Card } from '@/components/ui/card';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { QAStatusBadge } from '@/components/ui/status-badge';
import type { QAReport, QAStatus } from '@/lib/types';

/** How many reports the card names; its link says so and leads to every one of them. */
const LISTED = 10;

/** Reports that need a look come first; the order of the API holds within a verdict. */
const ATTENTION: Record<QAStatus, number> = { fail: 0, inconclusive: 1, pass: 2, skip: 3 };

/**
 * Why a report stored as a pass is not shown as one: the names of its shortcut checks, all of
 * them skipped. A report from before the gate ran such checks has none to name.
 */
function SkippedShortcuts({ report }: { report: QAReport }) {
  const names = gateGroups(report)
    .flatMap((group) => (group.key === 'shortcut' ? group.checks : []))
    .map((check) => check.name)
    .join(', ');
  const reason = names ? `Skipped: ${names}` : 'No shortcut check ran';
  return (
    // It takes the room the name leaves, up against the badge: cut with an ellipsis where that is
    // too little, whole on hover, and never so short that its first word is lost.
    <span
      title={reason}
      className="min-w-16 flex-1 truncate text-end text-caption-1-regular text-text-secondary"
    >
      {names ? (
        <>
          Skipped: <span className="font-mono">{names}</span>
        </>
      ) : (
        reason
      )}
    </span>
  );
}

interface QAGateCardProps {
  /** Every QA report; undefined while loading. */
  reports: QAReport[] | undefined;
  error?: string;
}

/**
 * The QA gate's verdict on each environment, the ones that need a look first: a name and one
 * verdict per row, and the row opens the report with its checks. The verdict is the one the gate
 * stands behind (`gateVerdict`): a pass that no shortcut check backs reads inconclusive, with the
 * skipped checks named beside it. The rows sit in as many columns as fit, so the card reads the
 * same in a narrow side column and across the page.
 */
export function QAGateCard({ reports, error }: QAGateCardProps) {
  const rows = reports
    ?.map((report) => ({ report, verdict: gateVerdict(report) }))
    .toSorted((a, b) => ATTENTION[a.verdict] - ATTENTION[b.verdict])
    .slice(0, LISTED);
  return (
    <Card
      title="QA gate"
      flush={Boolean(rows?.length)}
      actions={<AllLink href="/qa/" noun="reports" listed={rows?.length ?? 0} total={reports?.length} />}
    >
      {rows?.length ? (
        <ul
          aria-label="QA gate by environment"
          className="grid grid-cols-[repeat(auto-fill,minmax(min(22rem,100%),1fr))]"
        >
          {rows.map(({ report, verdict }) => (
            // 36px with its line, the height of a table row, so this list and a table beside it end level.
            <li key={report.environment} className="h-9 min-w-0 border-t border-separator-border">
              <Link
                href={`/qa/?env=${encodeURIComponent(report.environment)}`}
                className="flex h-full items-center justify-between gap-3 px-4 outline-none transition-colors hover:bg-background-secondary-hover focus-visible:ring-2 focus-visible:ring-border-focus-ring focus-visible:ring-inset"
              >
                <span
                  title={report.environment}
                  className="min-w-0 truncate font-mono text-body-2-regular text-text-primary"
                >
                  {report.environment}
                </span>
                {verdict !== report.status && <SkippedShortcuts report={report} />}
                <QAStatusBadge status={verdict} />
              </Link>
            </li>
          ))}
        </ul>
      ) : error || rows ? (
        <EmptyState title={error ? 'Could not load QA reports' : 'No QA reports yet'}>
          {error ?? (
            <span>
              Check an environment with <code className="font-mono">deepgym qa &lt;environment&gt;</code>
            </span>
          )}
        </EmptyState>
      ) : (
        <Loading label="Loading QA reports" />
      )}
    </Card>
  );
}
