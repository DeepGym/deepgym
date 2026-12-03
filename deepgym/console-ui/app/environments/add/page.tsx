import type { Metadata } from 'next';
import { AddEnvironmentPage } from '@/components/environments/add-environment-page';

export const metadata: Metadata = { title: 'Add environment' };

export default function Page() {
  return <AddEnvironmentPage />;
}
