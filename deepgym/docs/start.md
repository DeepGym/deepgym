# Start here

A gym is something to train or test an AI model on: a task, a grader that scores each answer from 0
to 1, and a solution that gets full marks.

[Install DeepGym][install] first: Python 3.10 or later, one `pip install`, no account.
On Windows, use [WSL][wsl] with Ubuntu, and follow the steps for Linux there.

## What do you have?

- **A repository with fixed bugs:** `deepgym build ./repo --agent claude --headless`\
  It writes a gym from one real fix, on its own: the bug as the task, the code as it was before, a
  grader, and wrong answers that must fail. That mostly takes 10 to 40 minutes; one build took us 76.
  Needs Docker running, or E2B as in "Without Docker" below, and Claude Code with an API key or signed
  in (on Linux its sandbox needs `bubblewrap` and `socat`). Read first: [packages that your code
  needs][packages], and how to [choose the bug][request].
- **Records, rules and past decisions:** `deepgym build ./records --agent claude --headless`\
  Put into the folder the records, such as CSV files, the rules as text, and what people decided, with
  dates. One build makes one task, not one for each decision: usually a function that applies the rules
  to a record. To say which task you want, add its words, such as
  `--request "Work out the refund that we owe a customer for a late delivery."` It takes as long as for
  a repository and needs the same. The provider of Claude Code's model gets what the agent reads. Read
  next: [the request][request].
- **A function whose right answers you know:** `deepgym new my_gym --kind function`\
  In a second, you have a small gym that works, to rewrite for your function. Needs nothing else.
  Read next: [the files of a gym][files].
- **Harbor tasks:** `deepgym check ./tasks/TASK --mode e2b`\
  Once the task's image is built, you know whether it works: its own solution must score 1, and no change
  at all 0. Needs an E2B key and `deepgym[e2b]`. Without them, `deepgym harbor import ./tasks` shows which
  tasks it can read. Read next: [which command does what][harbor].
- **A tool or a desktop that an agent should use:** `deepgym new my_gym --kind multi-turn`\
  In a second, you have a small gym that works, in which an agent acts step by step and the grader looks
  at what it left. Needs nothing else. Read next: [a tool with an API][tools], or [a desktop][desktop],
  which you define in Python.

## From a repository to a gym that you can trust

`./my_gym` stands for the folder that the build names at its end.

1. **Build it:** `deepgym build ./repo --agent claude --headless`\
   Needs Claude Code or Codex, and Docker, or E2B as in "Without Docker" below. If your code imports
   packages, first [put them where the gym will run][packages], or the build fails.
2. **Write wrong answers into `./mine`, before you open `verifier.py` or `controls/`.**\
   Needs only the gym's `task.md` and `repo/`. The next paragraph says how. Or let Claude Code write
   them in ten minutes to an hour, and QA does step 3 with them:
   `deepgym qa ./my_gym --mode docker --second-ai claude` ([what it sees][second]). If you want both,
   start it before step 3: it does not start while an answer of yours still waits for you.
3. **See whether one gets through:** `deepgym qa ./my_gym --mode docker --answers ./mine`\
   Needs Docker.
4. **See how hard it is:** `deepgym screen ./my_gym --mode docker --agent claude-code --model opus --effort high --attempts 3`\
   Needs Claude Code and Docker. Without Claude Code it needs an API key: `--agent openai-completion`
   with `deepgym[openai]`, or `--agent anthropic-completion` with `deepgym[anthropic]`. If the solver
   works in a shell and leaves files, these two are `openai-tool` and `anthropic-tool`. If no attempt
   solves it, run it again without `--effort` and with `--out highest.jsonl` before you call it hard:
   the model then thinks as hard as it can. That takes much longer, and it may never finish an answer.
5. **Read `verifier.py` and the end of `SOURCE.md`, and approve:** `deepgym qa ./my_gym --mode docker --mutants --approve --by NAME`\
   Needs Docker, and your judgement. The build shows that end above its verdict, with the file's path.

**How to write a wrong answer.** It is usually a diff. Copy the gym's `repo/` to a place beside the gym,
and make a folder `mine` there too. In the copy, run `git init` and `git add .`, change the code, and run
`git diff --output=../mine/wrong_1.diff`. Do this before you read the grader: once you know it, you no
longer see what it misses, and the checks of a build do not find every hole. If a wrong answer gets full
marks, repair `verifier.py` and repeat step 3 ([more on such answers][answers]), or
[let an agent repair it][repair].

**Without Docker,** let the gym run in E2B's sandboxes: `pip install 'deepgym[e2b]'`, set `E2B_API_KEY`,
and give each of these commands `--mode e2b` in place of `--mode docker`, the build too. E2B then gets
the gym's files. Or run it on your own machine: step 1 takes `--mode local --unsafe-local-qa`, step 4
`--mode local --allow-local-exec`, and each `qa` goes without `--mode`. The grader then runs as you, and
already during the build, before you have read it. So do that only with a repository or records that you
trust. A gym whose solver works in a shell still needs a sandbox for step 4.

**You build with the Claude Code or Codex that you already have** (`--agent codex`), and step 4 measures
with that Claude Code too: it gives its one answer without tools, or works in the gym's sandbox
([how][measure]). If your login expires during a build and no other Claude Code on this machine
renews it, the build ends. Start `claude`, which renews it or asks you to sign in. Then run the
command that the build printed last, and it goes on where it stopped. A token from
`claude setup-token`, set as `CLAUDE_CODE_OAUTH_TOKEN`, avoids that ([more][login]). If an API key is
set in your terminal, the build and step 4 both take it, and the provider bills it. Codex can't run
without its shell, so with Codex alone step 4 needs an API key.

Later: `deepgym register ./my_gym --as NAME` collects gyms under one name, which `check`, `qa` and
`screen` take in place of a folder. See [each run in your browser](console.md),
[compare two models](compare.md), and [train](training/trl.md).

[install]: https://github.com/DeepGym/deepgym#quickstart
[wsl]: https://learn.microsoft.com/en-us/windows/wsl/install
[packages]: authoring/build-with-an-agent.md#packages-that-your-code-needs
[request]: authoring/build-with-an-agent.md#the-request
[files]: authoring/new-check-qa.md#the-files
[harbor]: environments/importers.md#harbor-tasks
[tools]: agent-harnesses.md#api-tool-agents
[desktop]: environments/computer-use.md#an-episode
[answers]: authoring/qa-gate.md#answers-of-somebody-who-has-not-seen-the-verifier
[second]: authoring/second-ai.md
[repair]: authoring/second-ai.md#let-an-agent-repair-the-verifier
[measure]: screen.md#the-claude-code-you-already-have
[login]: authoring/build-with-an-agent.md#agent-home
