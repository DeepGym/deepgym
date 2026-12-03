'use client';

import { useRouter } from 'next/navigation';
import { ThemeProvider } from 'next-themes';
import type { ReactNode } from 'react';
import { RouterProvider } from 'react-aria-components';
import { DirectionProvider } from '@/components/foundations/direction/direction';
import { GlossaryProvider } from '@/lib/glossary';

/**
 * Theme (dark by default), LTR direction, client-side navigation for react-aria links, and the
 * glossary every page explains names with.
 */
export function Providers({ children }: { children: ReactNode }) {
  const router = useRouter();
  return (
    <ThemeProvider attribute="class" defaultTheme="dark" enableSystem={false} disableTransitionOnChange>
      <DirectionProvider locale="en-US">
        <RouterProvider navigate={router.push}>
          <GlossaryProvider>{children}</GlossaryProvider>
        </RouterProvider>
      </DirectionProvider>
    </ThemeProvider>
  );
}
