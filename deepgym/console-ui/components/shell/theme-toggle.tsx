'use client';

import { RiMoonLine, RiSunLine } from '@remixicon/react';
import { useTheme } from 'next-themes';
import { IconButton } from '@/components/affect/icon-button-clean';

/** Switch between the dark (default) and light themes. */
export function ThemeToggle() {
  const { resolvedTheme, setTheme } = useTheme();
  const dark = resolvedTheme !== 'light';
  return (
    <IconButton
      size="sm"
      icon={dark ? <RiSunLine /> : <RiMoonLine />}
      label={dark ? 'Switch to light theme' : 'Switch to dark theme'}
      onClick={() => setTheme(dark ? 'light' : 'dark')}
    />
  );
}
