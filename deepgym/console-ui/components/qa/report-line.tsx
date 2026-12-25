import { CheckName } from '@/components/ui/explained-name';
import { timeAgo } from '@/lib/format';
import type { QAReport } from '@/lib/types';
import { gateReason, headlineParts, outageNote, reasonParts, SEE, shortcutGapReason } from './gate';
import { ShortcutGap } from './gate-rows';

/**
 * Why a report has its status, on one line of a list at any width: cut with an ellipsis where it
 * does not fit, whole on hover, and on keyboard focus of a check's name in it, which may be past the
 * cut. A report that is inconclusive for want of a shortcut check names its skipped checks, as in
 * every list. A last run that could not finish ends the line (`outageNote`).
 */
export function ReasonLine({ report }: { report: QAReport }) {
  const gap = shortcutGapReason(report);
  const { text, check, counts } = reasonParts(report);
  const note = outageNote(report);
  const whole = [gap ?? gateReason(report), note].filter(Boolean).join('. ');
  return (
    <span title={whole} className="block truncate has-focus-visible:whitespace-normal">
      {gap !== null ? (
        <ShortcutGap report={report} />
      ) : (
        <>
          {text}
          {check && (
            <>
              {' '}
              ({SEE} <CheckName name={check} />; {counts})
            </>
          )}
        </>
      )}
      {note && `. ${note}`}
    </span>
  );
}

/**
 * The verdict a report is shown with and its reason, over the checks it rests on: two lines at most
 * at any width, cut with an ellipsis. The check whose details have all of it comes first, so it is
 * never what is cut. A last run that could not finish has lines of its own under them, whole at any
 * width, and before it the age of this verdict.
 */
export function Headline({ report }: { report: QAReport }) {
  const { verdict, text, check, counts } = headlineParts(report);
  const note = outageNote(report);
  return (
    <>
      <span className="line-clamp-2">
        {verdict}
        {check && (
          <>
            , {SEE} <CheckName name={check} />
          </>
        )}
        : {text}
        {counts && ` (${counts})`}
      </span>
      {note && (
        <span className="block">
          Checked {timeAgo(report.created_at)}. {note}
        </span>
      )}
    </>
  );
}
