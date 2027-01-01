# Build a gym with Claude Code or Codex

Point the builder at a repository with history, a dataset with recorded resolutions,
or an app's workflow records and docs. Install DeepGym and sign in to the CLI you select.
Run on macOS or Linux (including WSL). Use a local checkout or export for sources
the agent cannot reach over the network. Download records too, and build from their folder: with
an address, a headless Claude Code runs no script of its own over them.

The first of these needs Claude Code and the second Codex, each signed in or with an API key,
and both need Docker running:

```sh
deepgym build ./repo --agent claude
deepgym build ./workflow-export --agent codex --headless --out ./workflow-build
```

Without Docker, let the gym run at [E2B](../sandboxes.md) with `--mode e2b`, or on your own machine. There
the grader that the agent writes runs as you:

```sh
deepgym build ./repo --agent claude --mode local --unsafe-local-qa
```

One build makes one task. From records, rules and past decisions that is usually a function that
applies the rules to a record, and not one task for each decision. To say which task you want, give
its words with [`--request`](#the-request).

If your code imports packages, put them where the gym will run before you build. Otherwise the
build ends without a gym that works: see [Packages that your code
needs](#packages-that-your-code-needs).

Install the CLI in any of the usual ways: with npm, pnpm, bun or yarn, with Homebrew, or with
its own installer. npm 12, and pnpm since version 10, run no install script unless you let them,
and the script of Claude Code puts its program in place:

```sh
npm install -g @anthropic-ai/claude-code --allow-scripts=@anthropic-ai/claude-code
pnpm add -g --allow-build=@anthropic-ai/claude-code @anthropic-ai/claude-code
```

The npm command also works with npm 10 and 11. Codex needs no such option.

A build starts the program itself. A link to it on your `PATH` is fine, and so is a script whose
last line is `exec` and the full path of a file with `claude` or `codex` in its name, such as
`exec /opt/homebrew/bin/codex "$@"`. What that script sets or adds does not reach the build, as
an option of it could open the sandbox. Any other script in front of the CLI ends the build with
exit code 2, and so does the link that mise or volta puts on your `PATH` in place of the program.
Then put the folder of the real CLI first on your `PATH`: `mise which` and `volta which` name it.

Before the session, the builder asks the CLI for its version, started as the build starts it.
Codex also runs one command in its sandbox. If that fails, the build ends with exit code 2. It
repeats what the CLI said and says what to do. If your machine has Node, the builder also tries
whether it starts [in the sandbox](#a-project-in-javascript).

It also makes sure that the gate can run at the end. It starts
one sandbox with `--mode`, Docker by default. If that fails, the build ends with exit code 2.
It says what is missing and which other modes there are, and it leaves no workspace. On Linux
it also looks for `bubblewrap` and `socat`, which the sandbox of Claude Code needs. Claude Code
has to be release 2.1.352 or a later 2.x.
The builder then says how long builds took us, what the agent asks and may do without asking,
and when the gate starts. In a terminal it waits for Enter before it makes the workspace and
starts the CLI. Builds with Claude Code took us 8 to 76 minutes, most of them under half an hour.
The CLI's default model for your login or key writes the gym: a build takes no model from your
own settings. A headless build with Claude Code names it, and in a terminal the top of Claude
Code's screen does. A headless build also prints a line when a check that the agent asked for has
begun, and one when it has ended: how long it took, and the first thing that did not hold. A check
that ends within 10 seconds gets none.

The default opens Claude Code in your terminal. Codex builds only with `--headless`
(see [Agent sandbox](#agent-sandbox)). In a terminal the gate starts once you type `/exit`,
and not before. The builder creates a new workspace outside
the source. From inside the source directory, the default is a new sibling.
The agent receives the source path or HTTP(S) URL and a packaged authoring guide.
With `--request` it also gets the words of an issue (see [The request](#the-request)).
Builds request `max` effort from Claude Code and `ultra`
from Codex. DeepGym sets no turn limit or wall-clock timeout on the authoring session.
The agent writes the gym under `envs/<name>/` and records the historical evidence
in `SOURCE.md` at the workspace root, beside `envs/`. For a repo task, review
the before revision, the later human fix and what the solver could see at the time.
`SOURCE.md` ends with what you have to check before you approve the gym: what the agent decided
where the request leaves something open, what it asks for beyond the request's words, and what no
case checks. The build shows you this list above its verdict, in the agent's words. If the agent
wrote none, a `--headless` build shows what it said last.

The CLI runs in its own process group, and DeepGym kills that group when the CLI exits.
That does not stop a shell command that is still running: both CLIs start each command
in a process group of its own. Such a command can still write to the workspace. DeepGym
then copies the gym and `SOURCE.md` into a new folder beside the workspace, named like
`WORKSPACE-gym-XXXX`. No agent command can write to that folder, so it is out of reach
of a command that kept running. Only the empty `.claude` folders that Claude Code leaves in a gym
stay behind. DeepGym prints the path of that copy, and the build's verdict is on it.
Review and approve that copy, not the gym in the workspace.
QA uses Docker by default. `--mode local` runs the authored verifier and any
multi-turn actions as your user. Use that mode only with inputs and code you trust.

A build takes one gym. To give one up, the agent writes the reason into the first line of
`SET_ASIDE.md` in that gym's folder. The builder names that gym and the reason, and the gate
checks the other one. If the agent leaves several and sets none aside, the build ends without
QA and says how to check the one you choose.
If the agent leaves no gym, the build says so. A `--headless` one repeats what the agent said
last, and can [go on](#go-on-with-a-build-that-ended-early) once that is settled.
A multi-turn gym whose solver writes code gets a verdict only with `--mode e2b`.
Its grader needs a judge that stays offline and a separate user for that code. Of the
sandboxes DeepGym starts by default, only E2B's has both. With `docker`, `modal` or `local`,
the agent asks for code in a function, script or repo-patch gym. With `daytona` or `apple`, only
a multi-turn gym that writes data files gets a verdict.

The gate begins with the checks of [`deepgym check`](new-check-qa.md) that run nothing: every
file is there, `metadata.json` holds only keys that DeepGym knows, and `verifier.py` parses. Nor
may a control begin with a line on who settled it (see [controls](qa-gate.md#controls)): an agent
can write that as well as a person can. If one fails, the gate ends there. Otherwise it runs
[QA](qa-gate.md).

During its session the agent gets the same checks from `deepgym qa`. If exactly these files have
passed there, DeepGym does not run them a second time: the build takes the report of that check, and
a line gives its time and the command that runs it all the same. DeepGym compares the name of the gym
and every file, with its permissions. QA runs at the end

- if anything in the gym is different from what was checked, or `SOURCE.md` is empty,
- if a check of these files failed, was inconclusive or stopped with an error, at any time,
- if the reference or a control of any gym of this build did not score the same on every run,
- after `--resume`, as DeepGym keeps nothing of the checks before that,
- with `--mode local`.

What runs nothing is done anew each time, such as the comparison with your commit below. And
`deepgym qa GYM --approve` always runs every check.

For coding deliveries, the builder exits 0 when QA passes with a deterministic reference,
a zero-reward empty answer, a zero-reward shortcut in `controls/must_zero/` and a nonempty
`SOURCE.md`. Core QA requires the authored `must_zero` shortcut to change a
measured outcome from a repeatable starting state. The builder also installs
regression controls in `controls/must_fail/`. For repo patches these exercise the
unchanged pre-fix files and a valid comment-only or blank-line edit. Every replay
of either probe must earn zero within QA's tolerance, with a verdict and no
`error_type`. If the bug is a crash, a probe may end with it, as long as some case ran
without it. These probes supply no designated shortcut coverage.
The builder also runs independently applicable partial reference hunks as
`must_fail` controls. If one hunk contains the whole fix, separate edit blocks
within it are tested when they produce a partial fix. Partial fixes may earn
partial credit and must score below full marks. If the task says what a part of the answer is
worth, the agent is asked for an answer without this part too, in `controls/must_score/`: it must
get the score that the task gives it (see [controls](qa-gate.md#controls)).

The agent copies the code from the commit before the fix with `deepgym new --from COMMIT --files`
(see [Start from your own code](new-check-qa.md#start-from-your-own-code)). The gate then
compares every file under `repo/` with that commit. It finds the commit in `SOURCE.md`, by its own
id or by that of the fix. It prints a line such as:

```text
due_dates: source_files: 4 of 5 files under repo/ are those of commit a3c963d0384d, byte for byte. The others: invoices/money.py (2 lines added, 31 left out)
```

Read the others before you approve the gym: the agent wrote them or cut them down. The gate does
not fail over them. If `verifier.py` itself uses one of the agent's own, the line says that a piece
of the grader lies under `repo/`. For a web address as the source there is no copy to compare with,
and the line says so.

In a build, `deepgym new` leaves out the example's own code and controls, such as
`repo/amounts.py` of a repo-patch gym, so none of them stays in the finished gym. The author
must supply a qualifying shortcut of their own.
For a gym with the example's interface, the builder also gets its standard wrong answers
from the installed package and runs them as `must_zero` controls. For example, it tries
`return len(amount)` on the stock repo-patch task. A package-generated answer alone cannot
satisfy the requirement of a shortcut.
The answer of a function or script gym is the fixed code alone, so nothing in it shows what
the code did before. If the source is a Git repository, the agent has to ship the old version
as `controls/must_fail/before_fix.py`, or only a comment that says why there is none, as for a
fix that only added something, or for a dataset in the repository. The gate and `deepgym qa`
grade it under the name `unchanged_fails`, and any reward fails the gym. A file with only a
comment is not graded, and the report repeats the comment. The gate is inconclusive without the
file, and when the old code ends in an error in every case, as one does that imports a module of
its own package.
For native repo patches, each reference replay must execute fixed code and
provide graded cases or a real test-driver exit status. The builder also grades
behavioral mutants of the fixed Python files as native diffs. For example, if the
stock cents task checked only `"0"` and `"0.29"`, multiplying by 101 instead of 100
would pass. A surviving mutant fails the gate and its description identifies the
missing distinction. If only the controls keep the gym from passing, the gate still runs the
mutants, so that the agent hears of both faults at once.
Python function and script answers also undergo mutation testing. Multi-turn
gyms face busy and random agents.
Unavailable evidence is inconclusive. An agent-created `approval.json` fails the build.
Anything that looks like Git metadata in the gym also fails it: an entry named `.git`,
`HEAD`, `commondir` or `config.worktree` in any letter case, or a `gitdir:` pointer file.
Every Git directory holds `HEAD`, so a planted repository cannot avoid the check, and a
later Git command or Git-aware shell prompt there would run its config. The check runs
before QA copies the gym or writes to it.
During the build, `deepgym qa` also refuses it in `envs/` and the workspace root, except for
an empty folder, which is no repository. At the end only the delivered copy is checked, so
run no Git command in the workspace.
Review the citations to confirm they support the task. QA does not measure difficulty, so a built
gym says `unmeasured` in its `metadata.json`. If a word such as `easy` stands there, it is the
agent's guess. [`deepgym screen`](../screen.md) measures it, also with
[the Claude Code you already have](../screen.md#the-claude-code-you-already-have).
For a multi-turn delivery that writes data and no code, the builder grades wrong
versions of each data file the reference writes, if `write_file` is all it uses to act.
For example, a ledger report can preserve the grand total while assigning amounts to the
wrong accounts. Each wrong version must miss full marks. One that earns them fails the
gate, and the report names it (see [mutation testing](qa-gate.md#mutation-testing)). A
function or script answer that is a JSON object or array is tested the same way.
QA cannot grade a wrong version of every output. It makes none when the reference uses
a command, a click or a tool call, and none of a file with no value it can change. A
replay that got no verdict is not graded either. In each case, even when all
authored controls pass, the builder reports `INCONCLUSIVE`. For a multi-turn delivery it
lists the uncovered output. Review `verifier.py` and add discriminating
`must_zero` controls before approving. For a single-turn answer it reports
`Missing: mutants_killed`.
A build ends with the verdict and its reason, and with what to do next, command by command.
It exits 0 if the gate passed, 1 if it failed, and 2 if nothing was decided
([exit codes](../cli.md#exit-codes)): evidence was skipped or inconclusive, the gate could not run,
the agent failed or left no gym, something was missing before the CLI started, such as a sandbox,
the CLI or its login, or the builder refused how it was called. Once a build has started, the
`status` in [its record](#the-build-record) says which it was. The workspace remains available
after failure.

Stopping a `--headless` build stops its agent. Ctrl-C, SIGTERM, SIGHUP (a closed terminal) and
SIGQUIT each kill the CLI's process group and end the command. In a shell, the exit code is 143
after SIGTERM, 129 after SIGHUP and 130 after the other two. A signal the command was started to
ignore stays ignored: a build under `nohup` goes on when its terminal closes. A headless one also
goes on when nobody reads its output any more, as after `| head -3`. Then only the lines are lost,
and [its record](#the-build-record) has the verdict. SIGKILL gives
the command no chance to stop its CLI, which then works on alone until it is done or you end
it. An interactive CLI holds the terminal, so Ctrl-C and a quit reach it directly. When you
close its terminal, or send SIGTERM to the command, the build stops the CLI and removes its
temporary folders, as a headless one does.

A passing gate means the automated checks passed. A verifier can recognize near-reference
mutants by their text and grade them more strictly than other answers. Mutants are a
finite set. A verifier that checks only a sum, a count, or a key set can still pass
while accepting the wrong values. The builder never approves a gym. A person must
read `verifier.py`, the list that ends `SOURCE.md`, and the reasons in any
`equivalent_mutants.json`, before running `deepgym qa --approve`.

Before you open `verifier.py` or `controls/`, write a few wrong answers of your own from the gym's
`task.md`, and from the code in `repo/` if it has any. Once you know the grader, you no longer see
what it misses. For a gym that takes patches, [a second AI](second-ai.md) can write some too. Then
score them (a multi-turn gym takes them only as [controls](qa-gate.md#controls)). None may earn
full marks:

```sh
deepgym run ./my_gym --solution wrong.py --mode docker
```

**When to read the grader:** scoring an answer runs it. In Docker or a cloud sandbox it can't reach
your files, so read it last, before you approve. With `--mode local` it runs on your own machine as
you, so read it once your answers are written, and before you score them.

`deepgym qa ./my_gym --mode docker --answers FOLDER` grades a whole folder of them, right ones too, and
keeps them for each later QA. The [page of the QA gate](qa-gate.md#answers-of-somebody-who-has-not-seen-the-verifier)
says how to name them. If a wrong one gets full marks, repair `verifier.py`, or
[let the agent repair it](second-ai.md#let-an-agent-repair-the-verifier).

Take the `--mode` of the build, which is Docker unless you gave another. If you built with an
image of your own, the gym names it. Score the gym's own `reference_solution.py` or
`reference_solution.diff` first. If that does not get full marks, something is missing there, such
as a package, and a 0 says nothing about an answer. A diff that does not apply gets 0 too.

Without `--mode` the grader runs in Daytona if `DAYTONA_API_KEY` is set, otherwise on your own
machine as your user, as with `--mode local`. There `deepgym run` says first that an agent wrote
it, if the gym was built on the same machine. So do `deepgym check` and `deepgym qa`, whose
default is `--mode local`.

### Packages that your code needs

The code of a gym can import what Python brings and what is installed where the gym runs. With
Docker that is a plain `python:3.12-slim`, and with `--mode local` it is the environment that
DeepGym runs in. So put the packages of your project there first. Do not install the project
itself: its installed copy has the fix, so the gym would not test the repair. The same goes for
an image that has your project in it, as one from your CI may.

With `--mode local`, make an environment that has DeepGym and your packages:

```sh
cd repo
uv venv ../gym-env && source ../gym-env/bin/activate
uv pip install deepgym -r pyproject.toml
deepgym build . --agent claude --mode local --unsafe-local-qa
```

With `-r pyproject.toml`, uv installs the packages that the file lists under `dependencies`, and
not the project. `--all-extras` adds the optional ones. If your packages are listed in
`requirements.txt`, name that file instead. pip takes that file too. If your packages can't stand
beside DeepGym's, use an image.

With Docker, build an image that has the packages. Save this as `gym.Dockerfile` in your
repository. If your packages are listed in `requirements.txt`, copy and name that file instead:

```dockerfile
FROM python:3.12-slim
COPY pyproject.toml .
RUN pip install uv && uv pip install --system -r pyproject.toml
```

Then build the image and name it with `--image`:

```sh
docker build -f gym.Dockerfile -t my-packages .
deepgym build . --agent claude --image my-packages
```

The build tries the image before the agent starts. It writes the name into the finished gym's
`metadata.json`, so nobody has to know which image a gym was built in: with `--mode docker`,
`deepgym run`, `deepgym check` and `deepgym qa` take it from there. Without `--mode`, `check` and
`qa` run the gym on your own machine, where its packages may be missing.

With E2B (`pip install 'deepgym[e2b]'` and your key in `E2B_API_KEY`), make a template instead, out of
a folder that holds `gym.Dockerfile` under the name `Dockerfile` and the file that lists your packages.
The second command makes it and prints its id, which `--image` takes:

```sh
mkdir -p ../my-packages && cp pyproject.toml ../my-packages && cp gym.Dockerfile ../my-packages/Dockerfile
python -c "from pathlib import Path; from deepgym.sandboxes import build_image; print(build_image('e2b', Path('../my-packages')))"
deepgym build . --agent claude --mode e2b --image ID
```

To build with `--mode modal`, name an image in a registry. What else an image needs is under
[Per-environment images](../sandboxes.md#per-environment-images).

To use one image for every Docker build of a shell, set `DEEPGYM_CONTAINER_IMAGE`: it is the
default of `--image`. A gym that was built with that variable up to version 0.8.21 does not name
its image. Write `"image": "my-packages"` into its `metadata.json` before you approve it.

To check before the build, import a package as your code does. If nothing is printed, it is there:

```sh
python -c "import dateutil"
docker run --rm my-packages python -c "import dateutil"
```

If a package is missing, the guide tells the agent to stop and to name it. Install it, or make an
image that has it, and [let the build go on](#go-on-with-a-build-that-ended-early). If a gym was
written all the same, the gate fails with a line such as:

```text
month_ends: packages_installed: the gym's code imports what is neither in the gym nor installed where it runs: dateutil. Install the package that brings it, in a version that does, but not the project
```

If your project itself is installed where the gym runs, the gate fails too, and
`reference_hidden` names the file.

The finished gym needs the same packages wherever it runs. QA names them in the line
`packages_installed`, and `deepgym check` on another machine says if one is missing there. An
image that you built has to get there too: build it there as well, or push it to a registry.

### A project in JavaScript

If your machine has Node, the agent can use it, with the `npm`, `npx` and `corepack` that came with
it. It is the Node that `node` starts in the folder where you start the build, also with nvm, fnm,
mise or volta. If that one does not start in a build, as conda's and Homebrew's on Linux, a line
before the session says so. The agent has no `pnpm`, `yarn` or `bun`.

Install your project's packages before the build, for example with `npm ci`. A build reaches no npm
registry, so `npm install` says at once which package is missing.

The agent cannot write in the source, and some tools write beside the tests, such as Vitest 5. They
run in a copy of the project in its workspace. A test that listens on a port works only in a Claude
Code build on Linux, and one that listens on a Unix socket in no build. So `tsx` does not start
there, but `node --import tsx` does.

The gym also needs Node, and the packages that its code imports, where its answers are graded. With
Docker, name [an image](#packages-that-your-code-needs) that has them besides Python. On a Mac,
`--mode local` gives such a gym no verdict.

The workspace of such a build has a `package.json` with nothing in it. Node looks for one in each
folder above a script, and on macOS it ends at one that a build does not read, such as one in your
home folder (seen with Node 24.24.0 and 26.15.1).

### The request

The agent looks for a request and the fix that settled it. A Git history often holds only the
fix. Then the agent writes the request itself, as somebody would who sees the fault and not the
fix, and says in `SOURCE.md` that it did. Such a request can still say too much, such as which line
is wrong, or leave out something that the grader checks. If you have the words of an issue that is
fixed in the repository, give them to the build:

1. Write them into a file. For an issue on GitHub, this command does it, with the address of your
   issue in it. It needs GitHub's tool `gh`, signed in. You can also copy the text out of your
   browser.

   `gh issue view https://github.com/OWNER/REPO/issues/142 --json title,body --jq '.title, .body' > issue.md`
2. Open the file and delete whatever tells the fix: the cause, the line that is wrong, a patch, a
   link to the pull request. The task shows these words to the model that has to find the fix, and
   the gate does not notice if they give it away.
3. Start the build:

   ```sh
   deepgym build ./repo --agent claude --request issue.md
   ```

In place of a file, `--request` also takes the words themselves. For records, rules and past decisions
one sentence is enough:

```sh
deepgym build ./records --agent claude --request "Work out the refund that we owe a customer for a late delivery."
```

Without it the agent chooses the task, writes that sentence itself, and says so in `SOURCE.md`.

Before the CLI starts, the builder says how many words it read, from where, and how they begin. It
puts them into the workspace as `REQUEST.md`, and a copy into the
[build record](#the-build-record). "Run again" in the DeepGym UI starts from that copy. If a build
ends without a gym and cannot go on, the command that it prints names your own file, with what it
holds by then.

### Go on with a build that ended early

A `--headless` build with Claude Code that ended without a gym can go on where it stopped. As it ends,
it prints the command for that, with its workspace. It names that folder at its start too:

```sh
deepgym build --resume ./deepgym-build-XXXX
```

If you set `DEEPGYM_BUILDS_DIR` for the build, the command that it prints sets it again: a build is
found by its [record](#the-build-record) in that folder.

The agent goes on in the same session, so it knows what it has read and written. Use this when

- you stopped the build with Ctrl-C, or it was killed,
- its login was refused, and you have started `claude` since, which renews it or asks you to sign in,
- your account had reached a limit, and that is over,
- the agent stopped because something was missing, such as a package, and it is there now.

The first lines say what the build is made from and where its gym is checked, as you asked for it at
the start. Of that you can change one thing: `--image NAME` takes the place of the image, after the
build has tried it. A build with `--mode local` asks for `--unsafe-local-qa` again.

**What you change in the workspace before that is kept,** and the gate checks it like the rest.

If the source is a Git repository and is at another commit by now, the build says so and tells the
agent to stay with the first one. It does not notice other changes of the source: files that nobody
has committed, or a folder without Git.

If the command was killed (SIGKILL), its Claude Code works on alone. `--resume` then names its
process: wait until that has ended, or end it. What it did alone is in the workspace, and not in the
[build record](#the-build-record) or the trace.

A build in a terminal, one with Codex, a repair, and a build that was stopped before its agent had done
anything cannot go on. `--resume` then names the command that starts them again.

A build that you stop while it checks its gym needs no agent any more. It prints the `deepgym qa` command
that checks the gym, and `--resume` names the same one.

The build's page in the DeepGym UI shows the command that goes on with it, or the one that checks its gym.

### Agent sandbox

The builder starts a CLI only in a sandbox the agent cannot widen: writes stay in the
workspace, its shell reaches the source host at most, and the commands it runs never get
the provider key in their environment. The CLI starts in the new workspace. DeepGym passes
ordinary runtime settings and the credential your own CLI calls its model with (see
[Agent home](#agent-home)). The agent's commands read only the paths listed in
[What commands can read](#what-commands-can-read).

#### What commands can read

In both CLIs, the commands the agent runs, and every process they start, can read nothing
at first. The sandbox then allows back only these paths:

- The workspace, a local source, and the copy of its Git history that a build reads for a
  source in a Git repository. The copy lies in the build's [record](#the-build-record) folder,
  `<id>`, until the CLI exits. If a build is killed (SIGKILL), the next one removes it.
- The build's own files in its [record](#the-build-record) folder: the launchers in
  `<id>/bin` and the Git config in `<id>/home`.
- For Claude Code, its temporary folder: a new one in `/tmp` with a name like `dgb-XXXXXXXX`,
  which goes when the CLI exits.
- The agent's CLI with all of its package, such as Codex with the `rg` it puts on its
  commands' `PATH`. From npm, pnpm, bun or yarn, Codex has two packages: the second one holds
  the program for your system. Codex's own installer puts its package into `~/.codex`, and
  nothing else in there opens.
- The other programs the build runs, each where its links lead: the Python that runs DeepGym
  with its virtual environment and the installation it was made from, the folder that holds
  the DeepGym package, and the programs the launchers start: `git`, and your
  [Node](#a-project-in-javascript) with the packages of its own `npm` and `corepack`, not the
  folder that holds them. For a program that Homebrew installed, that is its keg, the kegs its
  install receipt names and the prefix's `opt` folder of links, not the rest of the prefix,
  such as its `bin`, `etc` and `var`. On macOS it is also
  `/private/var/select`, the folder of links that `/bin/sh` and `/usr/bin/git` follow, and
  the developer tools folder it names. A link on the way to a program opens only itself,
  for Claude Code, never the folder that holds it.
- For Codex, two folders at most, so that the Python that runs DeepGym can start itself
  again by its own path, each only when a link on the way to that Python is in it: the `bin`
  of its virtual environment and the folder that holds its installation, such as uv's folder
  of Pythons, `~/.local/share/uv/python`. That second folder opens only when it holds
  nothing but Python installations, each a folder with a `bin/python3*` or a link to one,
  and uv's own `.cache`, `.gitignore`, `.lock` and `.temp`, none of them a link: any other
  file, folder or link in it keeps it closed. Never a home folder, yours or another user's,
  a folder at the top of one, hidden or not, such as `~/.local`, a folder that holds one,
  `/Users/Shared`, a folder at the top of the file system or the top folder of a disk, such
  as `/Volumes/X`, whatever the case of its name on macOS. Codex cannot open a single link:
  given a link's path, it allows where the link leads (seen with Codex 0.177.1).
- The certificate files that `SSL_CERT_FILE` and `NODE_EXTRA_CA_CERTS` name for a Claude
  Code build.
- The system's folders a process needs to start. Codex keeps its own list of them. Claude
  Code gets `/bin`, `/sbin`, `/usr/bin`, `/usr/sbin`, `/usr/lib`, `/usr/libexec`,
  `/usr/share`, `/System`, `/Library/Apple`, `/private/etc` and `/dev` on macOS, with the
  entries of the links `/etc`, `/tmp` and `/var` but not where they lead, and `/bin`,
  `/sbin`, `/usr`, `/etc`, `/lib`, `/lib64`, `/nix/store`, `/dev` and `/proc` on Linux.
  On macOS both can also read `/System/Library/Perl`, `/System/Library/Tcl` and
  `/Library/Ruby`, the libraries of the system's `perl`, `expect` and `ruby`.

Everything else stays unreadable, such as the rest of your home folder, other users' homes,
`/Users/Shared`, `/Volumes`, `/tmp`, `/var/tmp`, the rest of `/opt` and the files of other
builds, except that on macOS a Codex build's commands can also read the folders Codex's own
list of the system's folders opens, listed under Not covered. Inside the readable paths
these stay unreadable too, whether or not they exist when the build starts:

- These logins and keys in your home folder: `.ssh`, `.aws`, `.config/gcloud`, `.config/gh`,
  `.gnupg`, `.netrc`, `.git-credentials`, `.docker`, `.kube`, `.npmrc`, `.pypirc`,
  `Library/Keychains`, `.claude`, `.claude.json`, `.codex`, `.azure`,
  `.terraform.d/credentials.tfrc.json`, `.vault-token`, `.cargo/credentials.toml`,
  `.cargo/credentials`, `.m2/settings.xml`, `.gradle/gradle.properties`, `.config/rclone`,
  `.config/git/credentials`, `.zsh_history`, `.zsh_sessions`, `.bash_history`, `.gemini`,
  `.local/share/opencode`, `.modal.toml`, `.cache/huggingface/token`, `.huggingface`,
  `.config/github-copilot`, `.pgpass`, `.boto` and `.s3cfg`.
- Your Codex home, also when `CODEX_HOME` names another folder, and the login copy in the
  home of every build in the builds folder this build uses: its own, that of any other,
  also one that starts later.
- `~/.deepgym/builds`, if this build uses another builds folder.

They are closed as well to the tools that work on files without a command: Claude Code's `Read`,
`Grep`, `Glob`, `Edit` and `Write`, and Codex's `view_image` and `apply_patch` (seen with Claude
Code 2.1.358 and Codex 0.180.0 on macOS and Ubuntu 24.04). Claude Code does not start a command
that names one of them. On a Mac all this holds however you type the source's folder, such as
`~/projects` for `~/Projects`. If you build from one of these paths itself, such as `~/.claude`, it
opens to Claude Code and stays closed to Codex.

Codex sets these rules in its permission profile, and Claude Code with
`sandbox.filesystem.denyRead` and `allowRead` (seen with Codex 0.177.1 and Claude Code
2.1.346 on macOS). Keep the certificate files that `SSL_CERT_FILE` and
`NODE_EXTRA_CA_CERTS` name outside these stores: the commands of a Claude Code build that
use one inside them fail TLS.

Each build's commands keep their temporary files in the workspace's `.tmp`: `TMPDIR`,
`TMP`, `TEMP` and zsh's `TMPPREFIX` point there. Claude Code gives each command a temporary
folder in `/tmp/claude-<uid>`, which every Claude Code session of your user shares, whatever
its own variables say. So a Claude Code build sets them in `<id>/claude-env.sh`, a file
Claude Code loads before each command (`CLAUDE_ENV_FILE`), and gives Claude Code the short
temporary folder of its own named above (`CLAUDE_CODE_TMPDIR`). No command can change that
file or add one beside it.

Other failures, and what to do:

- A file a build needs outside these paths, such as data in another folder, is unreadable
  to its commands: put it in the source folder, or build from a folder that holds it.
- On Linux a build does not start from a folder that holds the folder of all builds, as your
  home folder holds `~/.deepgym/builds`. Build from the folder of your project, or give the
  builds another folder: `DEEPGYM_BUILDS_DIR=/some/other/folder deepgym build ...`. DeepGym
  makes that folder if it is not there. In an image whose home folder lies inside Python's own
  folder or a system folder, such as `/usr/src/app`, every build needs the variable.
- A program that is on your `PATH` only in your home folder itself, such as `~/git` with
  `~` on `PATH`, stops the build with a message, as a build reads nothing of your home
  folder itself. Put the program in a folder of its own on `PATH`. A `~/node` stops only a build
  with a Codex from npm.
- A folder that a `.pth` file or `PYTHONPATH` adds to Python's import path stays
  unreadable unless it is in the virtual environment, the Python installation or the
  folder with the DeepGym package. A package installed in editable mode from another
  folder, such as a checkout of a project, does not import in a build's commands: install
  it into the environment without `-e`.
- In a Codex build, a command that starts a program through a link fails when the folder
  that holds the link stays closed to its commands, in your home folder or outside it:
  Codex follows a link only in a folder its commands may read. The launchers start each
  program's real file, so `python`, `python3`, `deepgym`, `git`, `node` and `npm` work (on macOS
  `node` with the system's OpenSSL settings, unless a command sets `OPENSSL_CONF`), and the
  Python that runs DeepGym can start itself again by its own path, as `subprocess` with
  `sys.executable` and `multiprocessing` do (seen with uv 0.11.9, whose `uv sync` links a
  virtual environment's `python` to uv's link for the minor version, such as
  `cpython-3.14-macos-aarch64-none`). A virtual environment made with Homebrew's `python3`
  can too, as it links to Homebrew's `opt` folder, which the build reads anyway (seen with
  Homebrew's Python 3.15). It cannot when another link is on the way to that Python, or when
  the folder that holds its installation stays closed: Python still starts, but starting it
  again fails with `Operation not permitted`, a `multiprocessing` spawn `Pool` can hang
  instead of failing, and uv's Python 3.12 prints `Could not find platform dependent
  libraries` each time it starts there. A Claude Code build follows each link's own entry
  and works on macOS. On Linux its Python cannot start itself again when a link on the way is
  to a single file, as uv's `~/.local/bin/python3.14` is, leads to another folder at the top,
  as from `~/python` to `/opt/python3.14`, or leads to more than a Python, as a link left at
  `~/.local/share/uv` does (seen with Claude Code 2.1.352 and 2.1.358). `deepgym` and
  `python3` work there all the same. Then make the environment again: with `uv venv`, or with
  the real Python's path, when you made it with `python3.14 -m venv` and `python3.14` is uv's
  link in `~/.local/bin`; with `UV_PYTHON_INSTALL_DIR` set to the real folder of uv's Pythons
  when you moved uv's data folder and left a link at `~/.local/share/uv`; with the full version,
  such as `uv venv --python 3.14.4`, which links to that release's own folder, when uv's
  Pythons are in a folder that stays closed: at the top of your home folder, such as
  `UV_PYTHON_INSTALL_DIR=~/.pythons`, at the top of a disk, such as `/Volumes/X`, or beside
  other files.
- On Linux, every command of a Codex build can fail when the builds folder holds a folder
  your user cannot read: fix its permissions.

Not covered:

- All of a folder that holds what the build runs on stays readable, such as the
  installation of the Python that runs DeepGym, its virtual environment, the folder with
  the DeepGym package, the package of the CLI and a Homebrew keg, and for
  Codex the folder that holds the installation of that Python, such as uv's folder with
  every Python uv installed: keep keys out of those folders.
- On macOS, Codex's own list of the system's folders opens these folders whole to the
  commands of a Codex build (seen with Codex 0.177.1): `/Applications`,
  `/Library/Preferences`, where the network settings in
  `SystemConfiguration/preferences.plist` were read, `/private/var/db`, `/opt/homebrew/lib`,
  which holds the packages npm installed globally, and `/usr/local/lib`. Claude Code opens
  none of them.
- The commands of a Claude Code build cannot write in `/tmp/claude` or `/tmp/claude-<uid>`, the
  folders that all Claude Code sessions share (seen with Claude Code 2.1.352 and 2.1.358).
- On Linux a command of a Claude Code build does not fail when it writes outside the
  workspace. The write lands in a file system of its own, which goes with the command. The
  rules were checked there with the real CLI, 2.1.352 and 2.1.358 on Debian 12.
- From 0.8.7 to 0.8.18, the commands of a `deepgym build` with Claude Code were not confined on
  Linux: in a terminal, a command that you approved could read and change the files of your
  user, all but the logins that this page names, such as `~/.ssh` and `~/.aws`. A headless
  build ran only a short list of commands, which in a terminal ran without a question too. The
  [release notes](https://github.com/DeepGym/deepgym/releases/tag/v0.8.19) say what to look at.
- On Linux the rules for Codex were checked with the real CLI too, 0.177.4 and 0.180.0 on
  Debian 12, for what its commands read, with DeepGym's Python installed in six ways. The
  isolation is weaker there: build a source you don't trust on a machine or account that holds
  no keys. A source in `/tmp` does not work with Codex on Linux, for Codex denies all of `/tmp`
  to its commands.
- With `--unsafe-local-qa`, the agent's verifiers and actions run as you.

#### What Codex can read from a source at an address

In a build from an address, the commands of Codex can only read from the source's host:

- **Pages and files,** with `GET` and `HEAD` requests. A `POST` is refused, so an API that answers
  nothing else cannot be used.
- **Git repositories,** with `git clone`, from a source at `https://`. From one at `http://` it is
  refused. Clone without `--filter`, as Git fetches no missing files later in a build.
- **No URL at `http://`,** from a source at `https://`.
- **No URL with an encoded slash** (`%2F`) in its path, from a source at `https://`. Codex itself
  refuses it, as it does a backslash, `%5C`, `%25` or a single `%` there, and 0.180.0 also `;` and
  `%3B`. In GitLab's API, name a project by its number. If the URL of the source has one of these
  too, every page of the host can be read, but `git clone` is refused.

If your gym needs more than that, download the source yourself and give the build the folder: a
source on this machine has none of these limits. A build that ends without a gym says so too.

A refused request gets a 403 from Codex's network proxy and does not reach the host. To tell the
requests apart, the proxy opens the HTTPS connections of the commands on this machine and shows them
a certificate of its own. curl, Git, Node, pip, uv and Python up to 3.12 trust it, because Codex
names it in the variables that they read. Others can refuse it, such as Debian's `wget`, and `urllib`
and `requests` with Python 3.13 and later. So Codex is told to fetch pages with curl. If a script of
your project fetches with one of those, run it yourself and give the build the folder. The proxy
checks the certificate of the host itself: with one that this machine does not trust, every request
gets a 502, also with `curl -k`.

A build from an address needs Codex 0.157.0 or later. Tried with 0.157.0 and 0.180.0 on macOS and
Ubuntu 24.04, with curl 8.5 and 8.14, Git 2.47 to 2.56, Node 22 and 26, pip 26.3, uv 0.14 and Python
3.10 to 3.15.

#### Agent home

Each build gives the CLI a new, empty home of its own, `<id>/home` in the
[build record](#the-build-record) folder. It is the CLI's `HOME` and its config folder,
`CLAUDE_CONFIG_DIR` for Claude Code and `CODEX_HOME` for Codex, and none of your `XDG_*`
variables or `ZDOTDIR` is passed. The CLI loads none of your settings, instructions, memory,
history or login, nor the instructions of a Git repository around the workspace. It keeps its
state and its session transcript in that home with the build, and runs none of your shell
startup files, such as `.zshrc`, for the agent's shell.

Before 0.8.7, a build ran in your own home: its CLI kept its transcripts and other files in
your `~/.claude` and `~/.codex`, ran your shell startup files for the agent's shell, and used
your Git settings.

Claude Code in a build keeps no auto memory, puts no branch, status, commits or Git user of a
repository around the workspace into its prompt, has no `/login` or `/logout`, which could
sign out the login the build shares with your own Claude Code, and does not clone its plugin
marketplace from GitHub. It does not update itself and registers no handler for links to
Claude Code with your system. In a Git repository around the workspace it still
creates `.claude/` and `.claude/.cc-writes/` at the top, and five empty folders in `.git`:
`branches`, `glab-cli`, `objects/info/commit-graphs`, `remotes` and `worktrees`.

Claude Code and Codex send usage metrics to their makers, in a build as in your own sessions. If
you have switched that off, it is off in a build too: with `DISABLE_TELEMETRY`,
`DISABLE_ERROR_REPORTING`, `DO_NOT_TRACK` or `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC`, in your
environment or under `env` in Claude Code's user settings, or with `enabled = false` under
`[analytics]` in Codex's `config.toml`. If that file sends Codex's metrics to a collector of your
own, a build sends none.

The CLI's `PATH` is `<id>/bin`, then `/usr/bin:/bin:/usr/sbin:/sbin`, and Codex puts only its
own folders ahead of it for the agent's commands. `<id>/bin` holds
launchers for the `deepgym` of the Python that runs the build, that Python as `python` and
`python3`, `git`, your [Node](#a-project-in-javascript) as `node`, `npm`, `npx` and `corepack`,
and, for a CLI that starts through `/usr/bin/env`, the program that line names. Each launcher is a
`/bin/bash` script that starts the program's real file, its links followed, so no command passes
through a link to start it. Those of `npm` and `npx` set `npm_config_offline=true`, unless the
command has set it, and `npm_config_update_notifier=false`. Python gets its path in its virtual
environment as its name, which keeps the
environment, and also runs that environment's `deepgym` script. A macOS framework build of
Python, as Homebrew's and python.org's are, finds its environment only by the path it starts
by, so its launcher starts the environment's `python` by that path, through its links.
Nothing else on your `PATH`, such as `~/.local/bin`, is on it; the builder starts the CLI by
the full path of its program, its links followed. Git
in a build reads neither the system's config nor yours, has no credential helper and commits
as `DeepGym builder <builder@deepgym.invalid>`. The builder sets that identity and
`GIT_CONFIG_NOSYSTEM` and `GIT_CONFIG_GLOBAL`, and writes the identity and an empty
`credential.helper` to `<id>/home/.gitconfig` for Claude Code, which drops
`GIT_CONFIG_GLOBAL` from its commands.

Your CLI's credential is never in a file in the workspace. The CLI gets it in its
environment, or, for a Codex ChatGPT login, as a file in the build's own home without its
refresh token, deleted when the build ends.
For Claude Code it is the one your own Claude Code would use: `ANTHROPIC_AUTH_TOKEN` or
`ANTHROPIC_API_KEY`, else `CLAUDE_CODE_OAUTH_TOKEN`, else your stored login, with
`ANTHROPIC_BASE_URL` and `ANTHROPIC_CUSTOM_HEADERS`, from your environment or your user
settings. When your Claude Code uses Vertex (`CLAUDE_CODE_USE_VERTEX` set to 1, true, yes or
on, in any case), the build passes your `CLAUDE_CODE_USE_VERTEX`,
`ANTHROPIC_VERTEX_PROJECT_ID`, `ANTHROPIC_VERTEX_BASE_URL`, `CLAUDE_CODE_SKIP_VERTEX_AUTH`,
`CLOUD_ML_REGION`, each `VERTEX_REGION_<model>` and `GOOGLE_APPLICATION_CREDENTIALS` instead,
or the path of the default credential file in your gcloud folder (`CLOUDSDK_CONFIG`, else
`~/.config/gcloud`) when there is one, which the CLI reads in place. Claude Code 2.1.346 has
six other switches that pick where it sends its model requests, and so who pays, each picked
over Vertex: `CLAUDE_CODE_USE_BEDROCK` (Amazon Bedrock), `CLAUDE_CODE_USE_MANTLE` (Bedrock's
Mantle endpoint), `CLAUDE_CODE_USE_FOUNDRY` (Microsoft Foundry),
`CLAUDE_CODE_USE_ANTHROPIC_AWS` (Claude Platform on AWS),
`CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD` (Claude Platform on Google Cloud) and
`CLAUDE_CODE_USE_GATEWAY` (a Claude apps gateway at `ANTHROPIC_BASE_URL`, with its own
sign-in). When one of them is on, the build stops before it starts and names it: it sets up
none of these providers, so its Claude Code would send the requests on your Anthropic login
or key instead. Its other `CLAUDE_CODE_USE_*` switches, `CCR_V2`, `COWORK_PLUGINS`,
`NATIVE_FILE_SEARCH` and `POWERSHELL_TOOL`, pick no provider and do not stop a build. With
Vertex or without, the build uses your gateway and passes the certificate files your Claude
Code trusts, `NODE_EXTRA_CA_CERTS` and `SSL_CERT_FILE`, so it reaches a gateway a private CA
signed. It passes none of your proxy settings, such as `HTTPS_PROXY`, whose URL can hold a
password, so a host that reaches its model only through a proxy cannot build yet.
A stored login is passed
as its current access token, which the build's Claude Code cannot renew. When your own Claude
Code renews it meanwhile, a `--headless` build goes on with the new one where it stopped. A
build in a terminal then stops with an authentication error, and so does any build whose login
expires while nothing renews it. A headless one can still
[go on](#go-on-with-a-build-that-ended-early) after that. For a long build, set
`CLAUDE_CODE_OAUTH_TOKEN` from `claude setup-token`, or an API key. In a terminal, Claude Code
starts as on a first run, so it asks you to choose a theme and, if `ANTHROPIC_API_KEY` is set,
whether to use it. Choose Yes: No is marked. Its security notes then wait for Enter.
For Codex it is an OpenAI API key, as `CODEX_API_KEY`: your
`CODEX_API_KEY` or `OPENAI_API_KEY`, else the key your Codex signed in with. Else it is your
Codex's ChatGPT login: the build's Codex gets a copy of its mode, tokens, account id and last
renewal time as `auth.json` in its home, readable by you only. Nothing else in your
`auth.json` is copied. The copy is written just before the CLI starts and deleted when the
CLI exits, also when you stop the build. A build that was killed cannot delete it, nor one
you stop while it deletes it, so the next build deletes it when it starts. It checks that
the copy, its home and its build folder are not links, then deletes the copy without
following a link there; a copy it cannot delete is logged and stops no build.
The agent's commands cannot read the copy, that of another build in the same builds
folder, or your own Codex home (checked with Codex 0.177.1 on macOS). On Linux the isolation
is weaker.
The copy has no refresh token. Codex renews the login with
that token and each one works once, so a build that renewed it would sign your own Codex
out. The copy works until its access token expires or is revoked. Then run `codex login`,
or set `OPENAI_API_KEY` for builds: a build stops before it starts when the token has
expired or its expiry cannot be read, and when the CLI exits with an error the build says
what to do if the login was refused. The build stops before it starts when there is no
credential it can pass. Claude Code's login is looked for under `HOME`. If that is not your own
home folder, the message says so.

- **Claude Code** gets the same sandbox in a terminal and headless. It starts without
  your user, project and local settings, so their hooks, permission rules and MCP
  servers do not apply, and neither does a model or login helper set there. Nor does a
  permission mode: a build runs in manual mode and turns auto mode off, so the rules here decide
  and no model judges the commands. Only managed settings of an organization stand above that.
  Its shell
  sandbox is required, with no unsandboxed fallback. Shell writes are limited to the
  workspace and Claude's temporary folders, the shell reads only the paths in
  [What commands can read](#what-commands-can-read), and a host other than the source
  host is refused without asking. As this holds every command, they run without a question, apart
  from a few that Claude Code always asks about, such as one that changes `.claude` or `.git`.
  Headless, it refuses those. A command that the agent asks to run outside the sandbox runs inside
  it all the same. On a Mac, a process that a command left in the background can go on after the
  build, in the same sandbox.
  Headless with an HTTP(S) source, the builder allows only DeepGym's own commands and those under
  Git history. The file tools read a local source and edit the workspace
  without asking, and refuse to write anywhere else. The logins, keys and builds that are closed to
  the commands are closed to them too. A local source with `?`, `\(` or `\)`
  in its path, or with a folder or file name in its path that ends in whitespace, a dot or
  U+FEFF, is refused before the build starts: move or rename it first. If the builder finds another
  path that differs from that of the source only in letter case, such as `~/project` from
  `~/Project` on Linux, the file tools open neither of the two, and the agent reads the source with
  commands.
  Claude Code keeps the
  provider key for its own requests, and its sandbox starts no command with it. Its
  commands get the builder's other variables except `CLAUDE_CONFIG_DIR`,
  `GIT_CONFIG_GLOBAL`, your custom headers, a gateway's address and
  `GOOGLE_APPLICATION_CREDENTIALS`, and
  Claude Code's own session, sandbox, proxy and Git settings, with the workspace's `.tmp`
  as `TMPDIR`. Tested with Claude Code 2.1.352 and 2.1.358 on macOS and Linux. An older release
  may not know the settings that hold the commands and keep the key from them, so a build
  refuses it.
- **In a terminal**, Claude Code asks whether you trust the workspace folder before it starts
  to work. Choose Yes: No is marked. Inside a Git repository that question covers the whole
  repository. Claude Code still asks before a file tool reads outside the workspace, the source
  and the folder that holds the DeepGym package, and before an edit to
  a file that Git or Claude Code would later run or load from the workspace, such as a
  Git hook or `.mcp.json`. Headless, both are refused. The agent cannot write Claude Code
  settings files in either mode. The sandbox holds the agent, not you: a command you type after
  `!` runs outside it.
- **Git history.** A repository's config can name programs that Git log and show
  run. For a local source inside a Git repository, the builder clones that
  repository without a checkout or submodules into the build's own folder, and
  removes the clone when the CLI exits. The clone writes its own config. The Git commands that the
  builder names to Claude are pinned to that clone. Claude may run others too, and start Git in
  the source. A program that the source's config names then runs in the sandbox, as every
  command does. For an HTTP(S) source, Claude may
  `git clone -- URL` and change directory into the clone. In every case the named Git
  commands turn off fsmonitor, external and submodule diffs, textconv and
  signature programs, ignore system and global Git config and never fetch missing
  objects. Git diff is not one of them, because comparing a working tree runs a
  repository's filter drivers, and `--output` is denied, because it writes files.
  For an HTTP(S) source Claude may also run
  `curl -fsSL --proto -all,http,https -- URL` and WebFetch on the source host.
  For a file on `raw.githubusercontent.com`, WebFetch may also read `github.com`, where the
  repository's issues, pull requests and commits hold the request a gym is built from and
  its fix. The build prompt names those pages for a source in a GitHub repository. The shell
  still reaches only the source host.
- **Codex** builds only with `--headless`. Its terminal UI always loads your own
  Codex config, command rules and MCP servers, and no option leaves them out. Each
  one opened the sandbox when we tried it: a command your rules allow ran with no
  sandbox, a config table added a writable folder, and an MCP server started outside
  the sandbox. A command you approve there runs with no sandbox too. The headless
  command leaves your config and rules out, and turns off Codex's apps, which with a
  ChatGPT login add an MCP server, `codex_apps`, to the session, and its plugins, which
  it would list from the account at start. It turns off web search too, which runs at
  OpenAI and not in the sandbox, and the switches that Codex would ask an OpenAI host for
  at start. Codex still gets its model list, with the instructions for each model, from
  OpenAI. Its commands read only the paths in
  [What commands can read](#what-commands-can-read). It uses a permission profile that makes
  the workspace its only writable root; its temporary directory is the workspace's
  `.tmp`. If the profile refuses something, it fails: Codex asks neither you nor a model
  to allow it (seen with Codex 0.177.4 and 0.180.0 on macOS and Debian 12). Only an
  organization's own rules for Codex stand above that. Its shell has no network for a local
  source. For an HTTP(S) source, see [What Codex can read from a source at an
  address](#what-codex-can-read-from-a-source-at-an-address). Of the
  builder's variables, its shell gets only `PATH`, `HOME`, `TMPDIR`, `TMP`, `TEMP`, `TMPPREFIX`, `GIT_CEILING_DIRECTORIES`,
  the Git settings and identity above, `GIT_NO_LAZY_FETCH`, `DEEPGYM_BUILD_CHANNEL` and
  `DEEPGYM_QA_DIR`. Codex and its shell add `CODEX_*` variables, pager, color, terminal
  and locale settings, `LOGNAME`, the shell's `PWD`, `SHLVL` and `_`, and on macOS
  `__CF_USER_TEXT_ENCODING`. With an HTTP(S) source Codex adds those that name its proxy and its
  certificate. That shell is not a login shell, so its `PATH` is the CLI's
  with only Codex's own folders ahead of `<id>/bin`, such as the one that holds its `rg`;
  `/usr/local/bin` and the other folders macOS lists in `/etc/paths` are not added. Codex
  loads no `AGENTS.md` but the builder's guide in the workspace. Tested with Codex 0.177.1,
  whose terminal UI still has no option that leaves your config and rules out; the sandbox
  openings above were seen with 0.172.0.

The source URL must name one host: a DNS name or a literal IP address, with no
wildcard or user info.

Inside the CLI, in a terminal too, `deepgym qa envs/NAME --mode MODE` asks the parent
builder to check that gym with the selected backend. If the CLI ends that command, the check
goes on, and the next `deepgym qa` gets its report if the gym and `SOURCE.md` are unchanged.
`deepgym run envs/NAME --solution FILE` asks it to grade one answer, always with the selected
backend. That does not count as a check of the gym, and comes after one that still runs. The
child saves preview reports in `qa/` in the workspace, each with the
[cases that failed](qa-gate.md#the-cases-that-failed). The parent holds the backend
credentials, and it alone decides after the CLI exits whether the gate has to run once more. Any
build with `--mode local`, headless or interactive, requires `--unsafe-local-qa`. This runs the
agent-written verifier and
multi-turn actions as your host user, during authoring and in final QA, with
access to your files and credentials. Use this option only with trusted code.

In headless mode, DeepGym saves the CLI's stdout events as an ungraded authoring trace.
Open it with "Open session trace" on the build's page in the DeepGym UI; the list of
traces leaves it out. If the login was renewed meanwhile, a line there says so in place of the
refused request. A line also says where the build went on with `--resume`. The last row, "Session
ended", then gives the turns, time and tokens since that line, and the cost of the whole session.
Events can contain source data and tool output. DeepGym redacts
the supplied key, including its base64, hex and percent-encoded forms and copies split
over lines or strings, and the source URL's query and fragment. It also redacts values
that look like credentials: known token prefixes, URL passwords, private keys, values
with a secret name in config files, code and commands, and values with a random look on
a config line of their own. The CLI manages its own history. Interactive sessions use
the CLI's normal terminal and history. QA reports are also available in the DeepGym UI.
Review the provenance and grader before approving a gym. [QA controls](qa-gate.md) ·
[Approvals](approvals.md)

Most code and ordinary words stay readable in such a record, and so does a value that only
repeats its name, as in `DB_PASSWORD=password`, and a placeholder such as
`your-api-key-here`.

### Other coding CLIs

`--agent` knows two more names, only to say why the builder refuses them. It starts
neither CLI, because it cannot hold either one in a sandbox like those above.

- **opencode** does not sandbox the commands its agent runs. Its security policy
  says its permission rules are not isolation.
- **Gemini CLI** has a shell sandbox that is off by default. Its network setting is
  on or off, with no rule for one host. With the sandbox on, a headless run waits
  for a person to approve wider access after any command the sandbox denies, so the
  build would not end. Its `yolo` mode never waits, but gives every command the
  network. Seen with Gemini CLI 0.72.0.

A gym written with any other tool can still be checked with `deepgym qa`.

## History-backed example

DeepGym's pass@k change added a test for ten samples, three successes and two
draws. The human key is `1 - 21/45`. The builder test uses this recorded case
and the single-draw case from the same change. Its shortcut returns the
single-draw success rate for every value of k. A fake CLI writes the gym, and
the real local gate checks both the reference and the shortcut.
[Source change and tests](https://github.com/DeepGym/deepgym/commit/3a5f086e950453e56389d8c5f673b007f7900e96)

## The build record

Every build keeps a record of itself in `~/.deepgym/builds/` (set `DEEPGYM_BUILDS_DIR` to
choose another folder, for later commands too: `deepgym qa` and `deepgym settle` look there for
the build that made a gym). The DeepGym UI reads the records through its
[build routes](../console.md#builds). A record is written when the build starts and again
as it goes on: the source, agent and mode, the workspace, the gym the agent left, the copy
the gate checked and the gate's report. A headless build also keeps the CLI's stdout events
there as they arrive. The folder `<id>/` beside the record holds the CLI's own home for that
build (see [Agent home](#agent-home)), the words of its [request](#the-request) and, while the
CLI runs, the copy of the source's Git history. A build that goes on with `--resume` goes on in its
record too, which says `running` again and keeps the time of the first start.

| Status | Meaning | Exit code |
|---|---|---|
| `running` | The agent is writing, or the gate is checking | |
| `gate_passed` | The gate passed | 0 |
| `gate_failed` | The gate failed, or the gym the agent left could not be read, copied or checked: a link or a pipe in it, a file it may not read, Git metadata, an approval file, a stale builder control, a support file outside it, or files its own verifier changed during QA | 1 |
| `gate_inconclusive` | The gate could not decide, or was skipped | 2 |
| `gate_not_run` | The QA backend failed before the gate reported: its client, SDK, sandbox, provider or network (no Modal SDK, Docker down, no Daytona key, a dropped connection); `error` says which. There is no verdict | 2 |
| `agent_crashed` | The agent's CLI failed, or the build did before it started one, so the gate did not run | 2 |
| `agent_stopped` | The session ended without an error and left no gym to check, or several, so the gate did not run. `error` holds the agent's reason, such as a package that is missing | 2 |
| `interrupted` | The build was stopped before the gate reported: by Ctrl-C, by SIGTERM or by a terminal that closed | 130, 143 or 129 |

Once the gate has reported, the build keeps the gate's status whatever happens after: an
error saving the QA report, or a stop, changes only the exit code and the error.

Each stop writes `interrupted` before the command exits. In an interactive build
only the agent CLI hears Ctrl-C, because it has the terminal. So an agent that ends on an
interrupt, killed by SIGINT or exiting with 130 itself, stops the build the same way, and
the gate does not run. A build that is killed cannot write anything, so a record that
still says `running` after its process is gone reads as `interrupted`, with no end time
and no exit code.

Only your user can read the record's files. The source is stored the way the authoring
trace stores it: without a URL's query and fragment, and without values that look like
credentials. Each stdout line is redacted on its own as it arrives. When the CLI exits,
the whole stream is redacted as one and replaces those lines. Until then, a credential
the CLI printed over two lines is in the record, and it stays there if the build is
stopped first. What the agent, the gate or an error wrote in the record is redacted the
same way, read as one stream: the gym's name and the path to it, the gate's report and the
error that ended the build. The report's statuses, scores and time are DeepGym's and stay
whole, as do the source, agent, mode and workspace that a rerun reads. Three copies are not
redacted: the words of the request, as you gave them; the `<id>.log` of a build started from
the DeepGym UI, which holds what the command printed and what the agent CLI printed on stderr,
and from which a rerun reads why a build did not start; and the gate's report as the build also
saves it with the QA reports in `~/.deepgym/qa/`, which `deepgym qa` writes whole and the QA
pages read.

If the record cannot be written when the build starts, the build stops before the agent
starts. A later write that fails is reported once on stderr and the build goes on.
