import { PageHeader } from '@/components/ui/page-header';
import { GymSteps } from './gym-steps';

/** How a gym of your own gets onto the Environments page: the commands, in the order to run them. */
export function AddEnvironmentPage() {
  return (
    <>
      <PageHeader
        title="Add environment"
        breadcrumb={[{ label: 'Environments', href: '/environments/' }]}
        description="Build or write a gym, approve it, then register it to list it here."
      />
      <div className="@container">
        <GymSteps />
      </div>
    </>
  );
}
