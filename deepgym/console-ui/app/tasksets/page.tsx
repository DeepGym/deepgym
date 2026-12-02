import type { Metadata } from 'next';
import { Suspense } from 'react';
import { TaskSetsPage } from '@/components/tasksets/tasksets-page';

export const metadata: Metadata = { title: 'Task sets - DeepGym Console' };

export default function Page() {
  return (
    <Suspense>
      <TaskSetsPage />
    </Suspense>
  );
}
