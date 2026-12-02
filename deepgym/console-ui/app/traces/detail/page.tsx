import type { Metadata } from 'next';
import { Suspense } from 'react';
import { TraceInspector } from '@/components/traces/trace-inspector';

export const metadata: Metadata = { title: 'Trace' };

export default function Page() {
  return (
    <Suspense>
      <TraceInspector />
    </Suspense>
  );
}
