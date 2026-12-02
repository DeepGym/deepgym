import { Loading as LoadingRegion, Skeleton } from '@/components/affect/skeleton-clean';

const ROW_WIDTHS = ['62%', '48%', '55%'];

/** Placeholder rows while a section loads, as tall as the table rows they stand for. */
export function Loading({ label }: { label: string }) {
  return (
    <LoadingRegion label={label}>
      {ROW_WIDTHS.map((width) => (
        <div key={width} className="flex h-9 items-center">
          <Skeleton width={width} height={10} />
        </div>
      ))}
    </LoadingRegion>
  );
}
