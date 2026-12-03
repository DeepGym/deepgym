import { Card } from '@/components/ui/card';
import { CommandLine } from '@/components/ui/command-line';

/** The way to a first approved gym, in the order to take it: what each command is for, then the command. */
const STEPS = [
  { title: 'Build your first gym', command: 'deepgym build ./repo --agent claude' },
  { title: 'Read the verifier it wrote', command: 'less GYM/verifier.py' },
  // The approval as docs/authoring/approvals.md gives it. Docker is named because a gym built from
  // a repository has a diff for its reference, and local mode leaves the mutation check of a diff
  // inconclusive, which approves nothing.
  {
    title: 'Approve the gym',
    command: 'deepgym qa GYM --mutants --mode docker --approve --by "Your Name"',
  },
];

/**
 * What a new install shows in place of empty stats: the three commands that take a gym from a
 * repository to an approval, side by side where the page is wide enough for all three. A step is
 * a title and one command to copy; what the command does is in the docs, not in a paragraph here.
 * The one line under the steps says what the placeholder in the last two stands for.
 */
export function FirstGym() {
  return (
    <Card>
      <ol className="grid gap-3 @min-[60rem]:grid-cols-3">
        {STEPS.map((step) => (
          <li key={step.command} className="flex min-w-0 flex-col gap-1.5">
            <h2 className="text-section-title text-text-primary">{step.title}</h2>
            <CommandLine text={step.command} />
          </li>
        ))}
      </ol>
      <p className="mt-3 text-caption-1-regular text-text-secondary">
        <code className="font-mono">GYM</code> is the folder the build prints on its{' '}
        <code className="font-mono">Gym:</code> line.
      </p>
    </Card>
  );
}
