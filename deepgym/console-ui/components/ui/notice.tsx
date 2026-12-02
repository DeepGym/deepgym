import {
  type RemixiconComponentType,
  RiAlertFill,
  RiCheckboxCircleFill,
  RiErrorWarningFill,
} from '@remixicon/react';
import type { ReactNode } from 'react';
import { cx } from '@/utils/cx';

export type NoticeTone = 'neutral' | 'success' | 'warning' | 'error';

const TONE: Record<NoticeTone, { icon?: RemixiconComponentType; className: string }> = {
  neutral: { className: 'bg-background-secondary-default text-text-secondary' },
  success: { icon: RiCheckboxCircleFill, className: 'bg-verdict-pass-soft text-verdict-pass' },
  warning: { icon: RiAlertFill, className: 'bg-verdict-partial-soft text-verdict-partial' },
  error: { icon: RiErrorWarningFill, className: 'bg-verdict-fail-soft text-verdict-fail' },
};

/** The tone of a verdict line: success when passed, error when failed, neutral while there is none. */
export const verdictTone = (passed: boolean | null): NoticeTone =>
  passed === null ? 'neutral' : passed ? 'success' : 'error';

interface NoticeProps {
  tone: NoticeTone;
  children: ReactNode;
  /** Right-aligned note, e.g. when the verdict was reached. */
  meta?: string;
  className?: string;
}

/**
 * The one inset notice: a verdict line, a warning or why an action failed. A notice in a status
 * colour has a status mark, so the colour never stands alone; a neutral one is plain text. Errors
 * are announced as alerts, the rest as status.
 */
export function Notice({ tone, children, meta, className }: NoticeProps) {
  const { icon: Icon, className: colors } = TONE[tone];
  return (
    <div
      role={tone === 'error' ? 'alert' : 'status'}
      className={cx('flex items-start gap-2 rounded-md px-3 py-2 text-body-2-medium', colors, className)}
    >
      {Icon && <Icon aria-hidden className="mt-0.5 size-3.5 shrink-0" />}
      <span className="min-w-0 flex-1 break-words">{children}</span>
      {meta && <span className="shrink-0 text-caption-1-medium opacity-80">{meta}</span>}
    </div>
  );
}
