import { RiSearchLine } from '@remixicon/react';
import { Kbd } from '@/components/base/kbd/kbd';

/** Opens the command palette; shows its ⌘K shortcut. */
export function SearchButton({ onPress }: { onPress: () => void }) {
  return (
    <button
      type="button"
      onClick={onPress}
      className="flex h-9 w-full cursor-pointer items-center gap-2 rounded-lg bg-background-tertiary-default ps-2.5 pe-1.5 text-body-regular text-text-tertiary outline-none transition-colors hover:bg-background-tertiary-hover focus-visible:ring-2 focus-visible:ring-border-focus-ring"
    >
      <RiSearchLine aria-hidden className="size-4 text-foreground-icon-secondary" />
      <span className="flex-1 text-start">Search</span>
      <Kbd>⌘K</Kbd>
    </button>
  );
}
