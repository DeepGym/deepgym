import type { Metadata } from 'next';
import { Suspense } from 'react';
import { TraceInspector } from '@/components/traces/trace-inspector';

export const metadata: Metadata = { title: 'Trace - DeepGym Console' };

export default function Page() {
  return (
    <Suspense>
      <TraceInspector />
    </Suspense>
  );
}
