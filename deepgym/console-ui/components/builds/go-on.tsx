import { Card } from '@/components/ui/card';
import { CommandLine } from '@/components/ui/command-line';
import type { BuildDetail } from './types';

/** The command that goes on with a build that ended early. Nothing for a build without one. */
export function GoOn({ build }: { build: BuildDetail }) {
  if (!build.go_on_command) return null;
  return (
    <div className="mb-3">
      <Card title={build.gym_path ? 'Check the finished gym' : 'Go on where it stopped'}>
        <CommandLine text={build.go_on_command} />
      </Card>
    </div>
  );
}
