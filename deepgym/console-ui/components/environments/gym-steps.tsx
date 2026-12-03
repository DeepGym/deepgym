import { Card } from '@/components/ui/card';
import { CommandLine } from '@/components/ui/command-line';

/**
 * The way to a gym DeepGym lists, in the order to take it: what each command is for, then the
 * command. Check and approve are the two lines `deepgym new` prints for a gym it writes, in Docker,
 * approve with the flags that record an approval. Both run the gym's code, which an agent may have
 * written, and on this machine it could read the keys in the shell: a build runs it here only with
 * `--unsafe-local-qa`.
 */
const STEPS = [
  { title: 'Build a gym', command: 'deepgym build ./repo --agent claude' },
  { title: 'Check it', command: 'deepgym check GYM --mode docker' },
  // The approval as docs/authoring/approvals.md gives it. Docker is named because a gym built from
  // a repository has a diff for its reference, and local mode leaves the mutation check of a diff
  // inconclusive, which approves nothing.
  {
    title: 'Approve it',
    command: 'deepgym qa GYM --mutants --mode docker --approve --by "Your Name"',
  },
  { title: 'List it in DeepGym', command: 'deepgym register GYM' },
];

/** What a gym folder holds, as .github/CONTRIBUTING.md lists it. */
const FILES = [
  { name: 'task.md', words: 'the prompt the model sees' },
  { name: 'verifier.py', words: 'scores a solution: read it before you approve the gym' },
  { name: 'reference_solution.py', words: 'a correct solution, which must score 1.0' },
  { name: 'metadata.json', words: 'its id, name, difficulty, domain and tags' },
];

const code = (text: string) => <code className="font-mono">{text}</code>;

/**
 * The commands that take a gym folder to an approval and onto the Environments page, side by side
 * where the page has room: two by two, then all four in a row. A step is a title and one command to
 * copy. Under them, what a gym folder holds, what the placeholder stands for, and what the commands
 * need to run. A new install shows them on Overview, and Environments shows them under Add
 * environment.
 */
export function GymSteps() {
  return (
    <Card>
      <ol className="grid gap-3 @min-[48rem]:grid-cols-2 @min-[80rem]:grid-cols-4">
        {STEPS.map((step) => (
          <li key={step.command} className="flex min-w-0 flex-col gap-1.5">
            <h2 className="text-section-title text-text-primary">{step.title}</h2>
            <CommandLine text={step.command} />
          </li>
        ))}
      </ol>
      <div className="mt-3 flex flex-col gap-2 text-caption-1-regular text-text-secondary">
        <p>
          {code('GYM')} is a gym folder of your own: the one {code('deepgym build')} prints on its{' '}
          {code('Gym:')} line, or one you write. {code('deepgym new NAME --kind function')} writes a working
          example to edit, where {code('NAME')} is lowercase snake_case, such as {code('word_count')}. A gym
          folder holds:
        </p>
        <dl className="grid grid-cols-[max-content_minmax(0,1fr)] gap-x-3 gap-y-0.5">
          {FILES.map((file) => (
            <div key={file.name} className="contents">
              <dt className="font-mono text-text-primary">{file.name}</dt>
              <dd>{file.words}</dd>
            </div>
          ))}
        </dl>
        <p>
          Build, check and approve run the gym's code in Docker, so Docker must be running.{' '}
          {code('--mode local')} runs it on this machine instead, where it can read what your shell holds,
          such as API keys (a build also needs {code('--unsafe-local-qa')}): use that only for code you trust.
        </p>
        <p>
          Registered, a gym lists here as {code('local/')} and its folder name;{' '}
          {code('deepgym register --remove local/NAME')} takes it out.
        </p>
      </div>
    </Card>
  );
}
