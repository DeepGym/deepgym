import { TabList, type TabListProps } from '@/components/base/tabs/tabs';
import { cx } from '@/utils/cx';

/** The kit's TabList in a strip that scrolls sideways when its tabs outgrow the space, instead of clipping. */
export function TabStrip<T extends object>({
  className,
  ...props
}: Omit<TabListProps<T>, 'className'> & { className?: string }) {
  return (
    <div className="scrollbar-thin overflow-x-auto">
      <TabList {...props} className={cx('w-max min-w-full', className)} />
    </div>
  );
}
