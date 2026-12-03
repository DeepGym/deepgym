import { cx } from '@/utils/cx';

interface ShortIdProps {
  /** The whole id or hash. */
  value: string;
  /** Its color and spacing where it stands. */
  className?: string;
}

/** The first 8 characters of an id or a hash, in mono; the whole of it is in the tooltip. */
export function ShortId({ value, className }: ShortIdProps) {
  return (
    <span title={value} className={cx('font-mono', className)}>
      {value.slice(0, 8)}
    </span>
  );
}
