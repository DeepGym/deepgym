# Let a second AI try your gym

This page covers `deepgym qa --second-ai`: what you get, what the second AI sees, and what to do with
its answers.

```bash
deepgym qa ./my_gym --second-ai claude
```

Whoever wrote a verifier, a person or an agent, tends to test what they thought of. So Claude Code on
your machine writes answers to the gym without seeing the verifier: right ones, written in another
way than the fix, and wrong ones that a good programmer could hand in. QA then grades them. A wrong
answer with full marks shows what the verifier misses. A right one with less shows where it is unfair,
or that the answer is not right after all.

| | `deepgym qa` | with `--answers FOLDER` | with `--second-ai claude` |
| --- | --- | --- | --- |
| Who tries the verifier | DeepGym, with cheats that it knows and the gym's own controls | also somebody who has only the task | also Claude Code, which has not seen the verifier |
| What that shows | whether it holds against what its author and DeepGym thought of | what its author did not think of | what its author did not think of |
| What it takes | nothing more | that person's time | ten minutes to an hour, on its own |
| Which gyms | all | those that grade one answer and have a reference solution, also Harbor tasks | those that take patches, and [Harbor tasks](#a-harbor-task) |
| What a model provider gets | nothing | nothing | the task, the files under `repo/` and the fix |

## What you get

The command names each of these, and what is wrong with it if its author said so. A file beside the
report has more to decide by:

```text
## claude/wrong_2.diff is meant as wrong and scored 1

What is wrong with it, by claude-sonnet-5-6: It cuts the fraction off, so a negative number is rounded up.
The sentence of the task that it breaks, by claude-sonnet-5-6: "half(n) returns a whole number, rounded down."
Its input prints this, with the fix (-) and with the answer (+):

    - -2
    + -1

Prints something else: the code before the fix.
Prints the same as the fix: claude/right_1.diff, claude/right_2.diff, controls/must_pass/shift.diff.
The fix changed this, and only this answer does not do it. It is a hole in the verifier if the task asks for it.
```

QA is inconclusive as long as one of them waits for you. Nothing is decided without you:

- **The verifier is wrong.** Repair it, with cases for the rule and not for this one input: negative
  numbers, odd and even ones, and not only `-3`. While you work on it, `deepgym run ./my_gym
  --solution ANSWER.diff` tells in seconds what one answer scores now. The file beside the report names
  the path of each. Try the right ones too: they show if the repair goes too far. The next `deepgym qa`
  grades them all again. Then settle the answer as wrong: the kept ones lie on your machine alone, and a
  settled one goes with the gym as a control. Or settle it first, and
  [let an agent repair the verifier](#let-an-agent-repair-the-verifier).
- **You know what the answer is.** Say so with [`deepgym settle`](qa-gate.md#settle-an-answer). It
  becomes a control of the gym, with your name and your reason.
- **The task leaves it open.** Settle it as open. Or better, let the task say it, as long as nobody has
  trained on the gym.

How the answers are kept, compared and settled is on the page of [the QA gate][gate]. It is the same
for answers that a person wrote.

## Let an agent repair the verifier

Once you have settled the answers that the verifier grades wrongly, the agent of a
[build](build-with-an-agent.md) can repair it:

```bash
deepgym settle ./my_gym wrong_2 wrong_5 --as wrong --by "Jane Doe" --why "wrong for negative numbers"
deepgym build --repair ./my_gym --agent claude --headless
```

**The provider of its model gets the gym for this, with its verifier.** That is the difference to
`--second-ai`, which sends no verifier. What is hidden at the top of the gym's folder, such as an `.env`
with your keys, stays with you. Like a build, a repair needs Docker running, or another `--mode`.
`deepgym settle` ends with this command and the `--mode` that your gym was built with. Repairs took us 8
to 43 minutes. Without `--headless`, Claude Code works in your terminal.

It works on a copy, and `./my_gym` stays as it is. Of a wrong answer with full marks the agent gets the
input, what that prints, the sentence of the task and your reason. It gets neither the answer itself nor
what the verifier says of it, so that it writes cases for the rule. If the verifier refuses a right
answer, the agent gets that answer, and is told to let others through as well that are right in another
way. Where the verifier judges a text, such as an error message, some of those may still be refused. It
helps more if the task says what the text has to hold. A repair begins with QA of your gym, and of every
other answer the agent gets the list of the cases that it failed there.

It can change the verifier, its helper files and its time limits, add [controls](qa-gate.md#controls),
and let the `# expect:` line of one follow the verifier. It can also say why
[a mutant](qa-gate.md#mutation-testing) behaves like the fix. Nothing else of its work is taken.

If an answer came without an input, the agent gets the answer itself, and the command says so. Look then
whether the new cases are for the rule, or for this one answer. The command also says if an input shows
nothing where QA runs. Then your reason has to tell the mistake.

The repair counts only if it does no harm. For this, QA runs with every answer that is kept for the gym.
Each settled one has to score as you said, no right one may lose its full marks, no wrong one may get
them, and no case may be gone. Otherwise the command says what is wrong, and you still have your gym.
That QA runs once the agent has ended. If the agent got every answer itself, its own `deepgym qa` has
shown the same, and DeepGym does not run it again for
[exactly these files](build-with-an-agent.md#build-a-gym-with-claude-code-or-codex).

You can let the agent start anew, or mend the repaired copy by hand until `deepgym qa` of it passes. As long
as the repair has cost an answer or a case, that fails and says which. Once it passes, go on with the
steps below. The same command helps if Docker, say, stopped during the last check: you do not need the
agent again.

If you move or rename the copy, change nothing between the last `deepgym qa` before that and the first one
after it. A moved copy is known by what it held in the last run. If that has changed, `deepgym qa` passes
even if a case is gone.

Only you can decide that a case has to go, for example because it asks for something that the task does
not say. If that case is all that the repair has cost, copy the repaired gym over your own all the same,
and approve it there: `cp -Rf COPY/. ./my_gym/`, where COPY is the folder that the command names. In your
own gym, `deepgym qa` does not fail for a case that is gone.

If it counts, you have two gyms: your own as it was, and the repaired one in a folder of its own. The
command ends with what to do then, in this order:

1. Read what the agent said last. It names what the task leaves open, which is for you to decide.
2. See what it changed.
3. Let a second AI try the repaired gym. The holes that the repair was given are closed. Others can
   still be open, also of the same kind.
4. Approve it, and copy it over your own. The approval holds there too.

## What it sees, and what it does not

For a Harbor task this is different, as [its section](#a-harbor-task) says.

It gets a folder with the task as a solver gets it, the files under `repo/` before and after the fix,
and the fix. These go to the model provider of your Claude Code login or key, and nothing else of the
gym does. It gets neither `verifier.py` nor the files beside it, no controls and no report.

It has no network and writes in that folder alone. Besides that folder it can read the programs that it
runs, such as Python with the packages beside DeepGym and [your
Node](build-with-an-agent.md#a-project-in-javascript), and no other file of yours. Before each session
DeepGym tries whether the verifier is out of reach: Claude Code starts with the same settings, and a
stand-in for the model on your machine asks for the verifier in several ways. If one of them works, no
session starts, and the command says which.

If the verifier uses a file under `repo/` itself, such as a driver, the second AI can read that, and
the command names it. Then it knows what the verifier tries and what it does not. If the file shows how
answers are graded, move it beside `repo/`, and add its name to `support_files` in `metadata.json`. If
it lay at the top of `repo/`, your verifier finds it at the same place as before.

## What it needs

- macOS or Linux, including WSL.
- [Claude Code](build-with-an-agent.md), installed and signed in, or with an API key. It uses the
  default model of your login or key, at the highest effort. For another one give its full name, such
  as `--second-ai claude-sonnet-5-6`. With a key, the provider bills the session like any other use.
- A gym that takes patches, or [a Harbor task](#a-harbor-task), that does not fail QA.
- No answer that still waits for you, such as a wrong one of yours that got full marks. Otherwise
  nothing starts, and the command names the answer. If it shows a hole in the verifier, repair that,
  or settle the answer and [let an agent repair it](#let-an-agent-repair-the-verifier). If it shows
  none, [settle](qa-gate.md#settle-an-answer) the answer as what it is. Then start again.
- Ten minutes to an hour. Small projects took us 7 to 27 minutes, large ones 10 to 57. You can leave
  it alone.

If Claude Code is missing or signed out, or ends without an answer, the command says so and exits 2.
That is no verdict on the gym. If your login is renewed on your machine while it works, it goes on with
the new one.

What it does is in the folder `*.second-ai/` beside the report as it goes, in one folder for each
time, and the command names the file at the start. Ctrl-C stops it, and so does closing the terminal.
Its answers are not kept then.

Near its end the command shows the last words of Claude Code, which are there too, in `said.txt`. Read
them first, also if QA passes and no answer waits for you. Claude Code is told to begin with what the fix
does although the task rules it out, if it has seen that. Then it is to say what in the task can be read
in two ways, and what it did not try.

## A Harbor task

```bash
deepgym qa ./my_task --mode e2b --second-ai claude
```

Here Claude Code works at E2B, on the machine that the task gives its agents. Its answers are scripts,
as `solution/solve.sh` is. This is what is different:

| | A gym that takes patches | A Harbor task with a `solution/solve.sh` |
| --- | --- | --- |
| Where Claude Code works | on your machine, in a folder of its own | at E2B, on the machine of the task's agents |
| What it gets, and its model provider with it | the task, the files under `repo/` and the fix | `instruction.md`, `solution/` and what is on that machine |
| Its network | none | the internet if the task gives it to its agents, else none |
| Its model with `--second-ai claude` | the default of your login or key | Claude Opus 5.6 |
| What shows the mistake of a wrong answer | an input, which DeepGym runs with the fix and with the answer | [a script](qa-gate.md#answers-to-a-harbor-task), which DeepGym runs after the task's solution and after the answer |
| Where its answers run | wherever QA runs | at E2B only |
| What it takes | ten minutes to an hour | ten minutes to two hours |

**It does not see your tests.** DeepGym makes the machine from `environment/`. Neither `tests/` nor
`controls/` nor an earlier answer goes there. Before Claude Code starts, DeepGym searches the whole
machine for a copy of each file of `tests/`, also in the history of every git repository. If it finds
`tests/test.sh`, no session starts: take that copy out of the image, as every agent can read it too. A
copy of another file is named, before the session and after it. A copy that was changed or packed is not
found. And with the internet Claude Code can find what is public, such as the tests of a public task.

**What the tests say of an answer is for you alone.** It stands in two files beside the report, as for
[each answer to a Harbor task](qa-gate.md#answers-to-a-harbor-task). DeepGym gives them to no second AI,
also not in a later session, and searches the machine for a copy of them too.

**Its scripts are the programs of somebody else,** and many tasks run them as root. So QA runs them at E2B
only. With another `--mode` it grades none of them, says so and stays inconclusive. A script that you
settle becomes a control of your task, and that runs wherever QA runs. So read it before you settle it.

**A wrong answer with full marks is no hole where your task is open.** Claude Code is told to name what
can be read in two ways, and which of its answers that concerns. Before that it is to say what the
task's own solution does although the instruction rules it out, if it has seen that. Read its last words,
near the end of the output, before you settle an answer.

It uses the login or the key of the Claude Code on your machine. Both stay there, and DeepGym passes on
each call. If your login cannot use Claude Opus 5.6, the command says so, and you can name another model.
Some E2B accounts end every machine after an hour. If the session takes longer there, its answers are lost.

If the tests turn out to be wrong, [repair them yourself](qa-gate.md#answers-to-a-harbor-task).

## What it does not tell you

- That nothing was found is no proof. It tried a few answers. Another session, or another person, can
  find something else. A model can also miss just what a model of the same kind missed when it wrote
  the verifier.
- It tries its answers with the Python that DeepGym runs on. If the gym's packages are only in its
  image, it can try less.
- On a Mac, `--mode local` lets no input start a process. If one does, its answer still waits for you,
  and the question says that the input shows nothing. `--mode docker` may show more.

[gate]: qa-gate.md#answers-of-somebody-who-has-not-seen-the-verifier
