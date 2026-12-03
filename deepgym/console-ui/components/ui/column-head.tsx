import { InfoTip } from './info-tip';

/**
 * A column head that explains itself: what it measures is in the info tip beside its label. The
 * tip is part of the head, so a press or Enter on it sorts the column as one anywhere else in the
 * head does: the table puts keyboard focus on the tip, and a tip that kept its keys would leave a
 * keyboard no way to sort. A narrow table leaves the tips out with the columns it drops: two of
 * them there would cut every name to a few letters.
 */
export function ColumnHead({ label, tip }: { label: string; tip: string }) {
  return (
    <span className="inline-flex items-center gap-1">
      {label}
      <span className="inline-flex @max-[40rem]:hidden">
        <InfoTip label={label}>{tip}</InfoTip>
      </span>
    </span>
  );
}
