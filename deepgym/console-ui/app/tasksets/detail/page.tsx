import type { Metadata } from 'next';
import { Suspense } from 'react';
import { TaskSetDetailPage } from '@/components/tasksets/taskset-detail-page';

export const metadata: Metadata = { title: 'Task set - DeepGym Console' };

export default function Page() {
  return (
    <Suspense>
      <TaskSetDetailPage />
    </Suspense>
  );
}
