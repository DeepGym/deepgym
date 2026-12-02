import { cx } from '@/utils/cx';

/**
 * The wordmark in the pixel face, as on deepgym.io. The one brand mark of the app: the sidebar
 * header and the bar that stands in for it on a phone both show it, the bar at a smaller size.
 */
export function Logo({ className }: { className?: string }) {
  return (
    <span className={cx('font-pixel text-2xl font-bold tracking-tight text-text-primary', className)}>
      DeepGym
    </span>
  );
}
