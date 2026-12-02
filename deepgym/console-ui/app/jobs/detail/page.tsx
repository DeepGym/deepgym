import type { Metadata } from 'next';
import { Suspense } from 'react';
import { JobDetailPage } from '@/components/jobs/job-detail-page';

export const metadata: Metadata = { title: 'Job - DeepGym Console' };

export default function Page() {
  return (
    <Suspense>
      <JobDetailPage />
    </Suspense>
  );
}
