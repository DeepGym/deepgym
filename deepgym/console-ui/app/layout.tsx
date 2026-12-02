import { GeistMono } from 'geist/font/mono';
import { GeistPixelSquare } from 'geist/font/pixel';
import { GeistSans } from 'geist/font/sans';
import type { Metadata } from 'next';
import type { ReactNode } from 'react';
import { AppShell } from '@/components/shell/app-shell';
import { Providers } from '@/components/shell/providers';
import './globals.css';

export const metadata: Metadata = {
  // A page sets only its own name; the tab reads "Traces · DeepGym". The Overview is "DeepGym":
  // a template does not reach the page of the layout's own segment.
  title: { default: 'DeepGym', template: '%s · DeepGym' },
  description: 'Browse environments, run evals, replay episodes and watch sandboxes.',
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${GeistSans.variable} ${GeistMono.variable} ${GeistPixelSquare.variable}`}
    >
      <body>
        <Providers>
          <AppShell>{children}</AppShell>
        </Providers>
      </body>
    </html>
  );
}
