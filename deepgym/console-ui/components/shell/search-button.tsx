import { RiSearchLine } from '@remixicon/react';
import { Kbd } from '@/components/affect/kbd-clean';

/** Opens the command palette; shows its shortcut. */
export function SearchButton({ onPress }: { onPress: () => void }) {
  return (
    <button
      type="button"
      onClick={onPress}
      className="flex h-7 w-full cursor-pointer items-center gap-2 rounded-md border border-separator-border bg-background-primary-default ps-2 pe-1.5 text-body-2-regular text-text-tertiary outline-none transition-colors hover:border-border-button-default focus-visible:ring-2 focus-visible:ring-border-focus-ring"
    >
      <RiSearchLine aria-hidden className="size-3.5 shrink-0" />
      <span className="flex-1 text-start">Search</span>
      <Kbd keys={['mod', 'K']} />
    </button>
  );
}
