import Link from 'next/link';
import { byAttention, gateVerdict, reportHref, shortcutGapReason } from '@/components/qa/gate';
import { ShortcutGap } from '@/components/qa/gate-rows';
import { AllLink } from '@/components/ui/all-link';
import { Card } from '@/components/ui/card';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { TableLoadError } from '@/components/ui/not-loaded';
import { QAStatusBadge } from '@/components/ui/status-badge';
import type { QAReport } from '@/lib/types';

/** How many reports the card names; its link says so and leads to every one of them. */
const LISTED = 10;

/**
 * Why a report reads inconclusive for want of a shortcut check (`shortcutGapReason`): its skipped
 * shortcut checks, named as a gate row names skipped checks, or that it has none to name. The
 * tooltip says the same in plain text. Nothing for any other report.
 */
function SkippedShortcuts({ report }: { report: QAReport }) {
  const reason = shortcutGapReason(report);
  if (reason === null) return null;
  return (
    // It takes the room the name leaves, up against the badge: cut with an ellipsis where that is
    // too little, whole on hover, and never so short that its first word is lost.
    <span
      title={reason}
      className="min-w-16 flex-1 truncate text-end text-caption-1-regular text-text-secondary"
    >
      {/* The row is a link to the report, which explains each check. */}
      <ShortcutGap report={report} inLink />
    </span>
  );
}

interface QAGateCardProps {
  /** Each gym's newest QA report, one per gym as the QA page lists them; undefined while loading. */
  reports: QAReport[] | undefined;
  error?: string;
}

/**
 * The QA gate's verdict on each environment, the ones that need a look first: a name and one
 * verdict per row, and the row opens the report with its checks. The verdict is the one the gate
 * stands behind (`gateVerdict`): a pass that no shortcut check backs reads inconclusive. A report
 * that is inconclusive for want of a shortcut check has its skipped checks named beside the
 * verdict. The rows sit in as many columns as fit, so the card reads the same in a narrow side
 * column and across the page.
 */
export function QAGateCard({ reports, error }: QAGateCardProps) {
  // By `gateRank`, as the QA page sorts its table, so the card names the first rows of that page.
  const rows = reports
    ? byAttention(reports)
        .slice(0, LISTED)
        .map((report) => ({ report, verdict: gateVerdict(report) }))
    : undefined;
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
                href={reportHref(report.environment)}
                className="flex h-full items-center justify-between gap-3 px-4 outline-none transition-colors hover:bg-background-secondary-hover focus-visible:ring-2 focus-visible:ring-border-focus-ring focus-visible:ring-inset"
              >
                <span
                  title={report.environment}
                  className="min-w-0 truncate font-mono text-body-2-regular text-text-primary"
                >
                  {report.environment}
                </span>
                <SkippedShortcuts report={report} />
                <QAStatusBadge status={verdict} />
              </Link>
            </li>
          ))}
        </ul>
      ) : error ? (
        <TableLoadError what="QA reports" error={error} />
      ) : rows ? (
        <EmptyState title="No QA reports yet">
          <span>
            Check an environment with <code className="font-mono">deepgym qa &lt;environment&gt;</code>
          </span>
        </EmptyState>
      ) : (
        <Loading label="Loading QA reports" />
      )}
    </Card>
  );
}
