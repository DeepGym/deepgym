import { ShimmerText, Skeleton } from '@/components/affect/shimmer-loader';

const ROW_WIDTHS = ['92%', '74%', '56%'];

/** Placeholder while a page or panel loads its data: the label shimmering over skeleton rows. */
export function Loading({ label }: { label: string }) {
  return (
    <div role="status" className="flex flex-col gap-2.5 px-4 py-6">
      <ShimmerText className="text-body-2-medium">{label}</ShimmerText>
      {ROW_WIDTHS.map((width) => (
        <Skeleton key={width} width={width} height={10} />
      ))}
    </div>
  );
}
