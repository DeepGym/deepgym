import { Card } from '@/components/ui/card';
import { CommandLine } from '@/components/ui/command-line';

/** The way to a first verdict, in the order to take it: what each command is for, then the command. */
// TODO(#4): make step 1 `deepgym build <source> --agent claude` once the gym builder is merged.
const STEPS = [
  { title: 'Build your first gym', command: 'deepgym new my_gym --kind function' },
  { title: 'Check it as you edit', command: 'deepgym check ./my_gym' },
  { title: 'Run the QA gate', command: 'deepgym qa ./my_gym' },
];

/**
 * What a new install shows in place of empty stats: the three commands that take a gym from
 * nothing to a QA report, on one row where the page is wide enough for all three. Each command is
 * one line to copy; what it does is in its title and in the docs, not in a paragraph here.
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
    </Card>
  );
}
