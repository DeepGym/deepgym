import { CheckName } from '@/components/ui/explained-name';
import type { QAReport } from '@/lib/types';
import { gateReason, headlineParts, reasonParts, SEE, shortcutGapReason } from './gate';
import { ShortcutGap } from './gate-rows';

/**
 * Why a report has its status, on one line of a list at any width: cut with an ellipsis where it
 * does not fit, whole on hover, and on keyboard focus of a check's name in it, which may be past the
 * cut. A report that is inconclusive for want of a shortcut check names its skipped checks, as in
 * every list.
 */
export function ReasonLine({ report }: { report: QAReport }) {
  const gap = shortcutGapReason(report);
  const { text, check, counts } = reasonParts(report);
  return (
    <span title={gap ?? gateReason(report)} className="block truncate has-focus-visible:whitespace-normal">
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
    </span>
  );
}

/**
 * The verdict a report is shown with and its reason, over the checks it rests on: two lines at most
 * at any width, cut with an ellipsis. The check whose details have all of it comes first, so it is
 * never what is cut.
 */
export function Headline({ report }: { report: QAReport }) {
  const { verdict, text, check, counts } = headlineParts(report);
  return (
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
  );
}
