import type { Metadata } from 'next';
import { Suspense } from 'react';
import { BuildDetailPage } from '@/components/builds/build-detail-page';

export const metadata: Metadata = { title: 'Build' };

export default function Page() {
  return (
    <Suspense>
      <BuildDetailPage />
    </Suspense>
  );
}
