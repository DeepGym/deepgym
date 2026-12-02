import type { Metadata } from 'next';
import { Suspense } from 'react';
import { EnvironmentsPage } from '@/components/environments/environments-page';

export const metadata: Metadata = { title: 'Environments' };

export default function Page() {
  return (
    <Suspense>
      <EnvironmentsPage />
    </Suspense>
  );
}
