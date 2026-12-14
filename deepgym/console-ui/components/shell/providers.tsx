'use client';

import { useRouter } from 'next/navigation';
import { ThemeProvider } from 'next-themes';
import { type ReactNode, useEffect } from 'react';
import { RouterProvider } from 'react-aria-components';
import { DirectionProvider } from '@/components/foundations/direction/direction';
import { accountHider, keepAccountOffPage, pageAccount } from '@/lib/account';
import { GlossaryProvider } from '@/lib/glossary';

/**
 * Theme (dark by default), LTR direction, client-side navigation for react-aria links, the
 * glossary every page explains names with, and the filter that keeps the account DeepGym runs as
 * off every page (`keepAccountOffPage`).
 */
export function Providers({ children }: { children: ReactNode }) {
  const router = useRouter();
  useEffect(() => {
    const hide = accountHider(pageAccount());
    return hide ? keepAccountOffPage(document.documentElement, hide) : undefined;
  }, []);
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
