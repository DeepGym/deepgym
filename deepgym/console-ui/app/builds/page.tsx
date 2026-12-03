import type { Metadata } from 'next';
import { Suspense } from 'react';
import { BuildsPage } from '@/components/builds/builds-page';

export const metadata: Metadata = { title: 'Builds' };

export default function Page() {
  return (
    <Suspense>
      <BuildsPage />
    </Suspense>
  );
}
