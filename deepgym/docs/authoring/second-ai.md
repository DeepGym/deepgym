# Let a second AI try your gym

This page covers `deepgym qa --second-ai`: what you get, what the second AI sees, and what to do with
its answers.

```bash
deepgym qa ./my_gym --second-ai claude
```

Whoever wrote a verifier, a person or an agent, tends to test what they thought of. So Claude Code on
your machine writes answers to the gym without seeing the verifier: right ones, written in another
way than the fix, and wrong ones that a good programmer could hand in. QA then grades them. A wrong
answer with full marks shows what the verifier misses. A right one with less shows where it is unfair.

| | `deepgym qa` | with `--answers FOLDER` | with `--second-ai claude` |
| --- | --- | --- | --- |
| Who tries the verifier | DeepGym, with cheats that it knows and the gym's own controls | also somebody who has only the task | also Claude Code, which has not seen the verifier |
| What that shows | whether it holds against what its author and DeepGym thought of | what its author did not think of | what its author did not think of |
| What it takes | nothing more | that person's time | ten minutes to an hour, on its own |
| Which gyms | all | those that grade one answer and have a reference solution | those that take patches |
| What a model provider gets | nothing | nothing | the task, the files under `repo/` and the fix |

## What you get

For each of these, a few lines to decide by, in a file beside the report:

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
  settled one goes with the gym as a control.
- **You know what the answer is.** Say so with [`deepgym settle`](qa-gate.md#settle-an-answer). It
  becomes a control of the gym, with your name and your reason.
- **The task leaves it open.** Settle it as open, or better, let the task say it.

How the answers are kept, compared and settled is on the page of [the QA gate][gate]. It is the same
for answers that a person wrote.

## What it sees, and what it does not

It gets a folder with the task as a solver gets it, the files under `repo/` before and after the fix,
and the fix. These go to the model provider of your Claude Code login or key, and nothing else of the
gym does. It gets neither `verifier.py` nor the files beside it, no controls and no report.

It has no network and writes in that folder alone. Besides that folder it can read the programs that it
runs, such as Python with the packages beside DeepGym, and no other file of yours. Before each session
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
  default model of your login or key, at the highest effort. With a key, the provider bills the
  session like any other use.
- A gym that takes patches, with a reference solution that passes QA.
- Ten minutes to an hour. Small projects took us 7 to 27 minutes, large ones 10 to 57. You can leave
  it alone.

If Claude Code is missing or signed out, or ends without an answer, the command says so and exits 2.
That is no verdict on the gym.

What it does is in the folder `*.second-ai/` beside the report as it goes, in one folder for each
time, and the command names the file at the start. Ctrl-C stops it, and so does closing the terminal.
Its answers are not kept then.

The command ends with its last words, which are there too, in `said.txt`. Read them first, also if QA
passes and no answer waits for you: they tell what it did not try, which cases it would add, and often
where the fix does more or less than the task asks.

## What it does not tell you

- That nothing was found is no proof. It tried a few answers. Another session, or another person, can
  find something else. A model can also miss just what a model of the same kind missed when it wrote
  the verifier.
- It tries its answers with the Python that DeepGym runs on. If the gym's packages are only in its
  image, it can try less.
- On a Mac, `--mode local` lets no input start a process. If one does, its answer still waits for you,
  and the question says that the input shows nothing. `--mode docker` may show more.

[gate]: qa-gate.md#answers-of-somebody-who-has-not-seen-the-verifier
