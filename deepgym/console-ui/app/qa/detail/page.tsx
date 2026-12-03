import type { Metadata } from 'next';
import { Suspense } from 'react';
import { QAReportPage } from '@/components/qa/qa-report-page';

export const metadata: Metadata = { title: 'QA report' };

export default function Page() {
  return (
    <Suspense>
      <QAReportPage />
    </Suspense>
  );
}
