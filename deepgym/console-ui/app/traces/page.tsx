import type { Metadata } from 'next';
import { Suspense } from 'react';
import { TracesPage } from '@/components/traces/traces-page';

export const metadata: Metadata = { title: 'Traces - DeepGym Console' };

export default function Page() {
  return (
    <Suspense>
      <TracesPage />
    </Suspense>
  );
}
