import type { Metadata } from 'next';
import { Suspense } from 'react';
import { EnvironmentDetailPage } from '@/components/environments/environment-detail-page';

export const metadata: Metadata = { title: 'Environment' };

export default function Page() {
  return (
    <Suspense>
      <EnvironmentDetailPage />
    </Suspense>
  );
}
