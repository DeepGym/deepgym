# Sandboxes

This page covers where DeepGym runs answers: the providers, how to set each one up, the
isolation the sandbox modes give, and per-environment images.

## Providers

Pick a provider with `mode`. It works the same for `DeepGym`, `AsyncDeepGym` and
`dg.session()`:

```python
from deepgym import DeepGym

dg = DeepGym(mode='docker')
```

| `mode` | Runs on | Setup |
|---|---|---|
| `local` | A subprocess on this machine, under `sandbox-exec` (macOS) or `bwrap` (Linux) | None on macOS. On Linux, [`bubblewrap`](#local-runs-on-linux) |
| `docker` | A throwaway container with no network | A running Docker daemon |
| `apple` | A throwaway Linux VM from Apple's [container](https://github.com/apple/container) CLI (macOS) | `brew install container`, then `container system start` |
| `daytona` | A Daytona sandbox, cloud or self-hosted | `pip install "deepgym[daytona]"`, then `DAYTONA_API_KEY` (see below) |
| `modal` | A Modal sandbox, offline by default | `pip install "deepgym[modal]"`, then `modal token set` |
| `e2b` | An E2B sandbox, offline by default | `pip install "deepgym[e2b]"`, then `E2B_API_KEY` |
| `auto` (default) | Daytona when `DAYTONA_API_KEY` is set, otherwise `local` | |

- `auto` also falls back to `local`, with only a warning, if `DAYTONA_API_KEY` is set but
  `deepgym[daytona]` isn't installed. Pass `mode='daytona'` to make that an error.
- `local` is for development. SWE-bench Pro, image-based repo tasks
  (`RepoPatchEnvironment`) and CyberGym artifact tasks refuse it and raise `SandboxError`.
  Harbor (terminal) tasks refuse it with `IncompatibleTaskError`. A local session runs the
  agent's actions without isolation.
- [Linux desktops](environments/computer-use.md) run on E2B, with
  `pip install "deepgym[e2b-desktop]"`, or on Daytona.
  [Windows desktops](environments/computer-use.md#windows-desktops) need Daytona.
- SWE-bench Pro needs a sandbox with network, such as Daytona. For Terminal-Bench 2.0
  see [Harbor image and network settings](environments/importers.md#harbor-images-and-network).
- A provider that isn't ready fails fast, and the error says what to do: the Docker or Apple CLI
  not installed or not running, the provider's SDK not installed, or a key with a character that
  no key has, such as a typographic quote. A command then exits 2, never 1.

### Local runs on Linux

Install `bubblewrap` with your package manager. On Debian and Ubuntu that is
`sudo apt update && sudo apt install bubblewrap`. It works when this command prints nothing:

```bash
bwrap --ro-bind / / --dev /dev --proc /proc --unshare-all true
```

On Ubuntu 24.04 and later, AppArmor can stop it. The command then ends with `Permission
denied` or `Operation not permitted`, and DeepGym says that AppArmor stops it. Give `bwrap` an
AppArmor profile, as [Claude Code's docs](https://code.claude.com/docs/en/sandbox-troubleshooting#add-an-apparmor-profile-for-bubblewrap)
do for its own sandbox, or run the answers in Docker with `--mode docker`.

A Docker container gives `bwrap` too few rights. If DeepGym itself runs in one, run the answers on
[E2B](#e2b) or [Daytona](#daytona), or start the container with these options:

```bash
docker run --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt systempaths=unconfined IMAGE
```

**In gVisor,** which Modal runs its containers on by default, two bubblewraps that start at the same
moment get in each other's way. Since 0.8.24 DeepGym takes care of that. Before, a right answer could
score 0 there, lose some of its cases or get no verdict. If you kept the results, look for
`could not start the solution again` in the `output` of each run and in the errors of its cases, and
grade those answers again. Each start takes about twice as long there now. So raise a short
`timeout`, above all if your verifier starts the answer several times.

### Right answers that score 0 after some minutes

On an older Linux, a long training or a big evaluation in local mode can use up the kernel's
namespaces. They keep each answer apart from your machine, and every start of an answer takes a few.
Before DeepGym 0.8.24, right answers then scored 0 or got no verdict. Now each start waits for one.

**This is your case if all three hold:**

- `uname -r` shows a version before 6.3. Ubuntu 22.04, Debian 12 and Amazon Linux 2023 often have one.
- The answers run in local mode on that machine: `mode='local'`, or `auto` if it does not use Daytona.
- It began after some minutes of full load: rewards fell to 0, or a trainer logged that many samples
  `got no verdict and were kept out of training`. From 0.8.24 on, grading gets slow instead.

To be sure, run the `bwrap` command from [the section above](#local-runs-on-linux) a few times while
the machine is at work, as the same user. It then says one of these. The second comes on Ubuntu
22.04, and is not about your disk:

```text
bwrap: Creating new namespace failed: nesting depth or /proc/sys/user/max_*_namespaces exceeded (ENOSPC)
bwrap: Creating new namespace failed: No space left on device
```

**Scores from before 0.8.24:** if this was your case, grade those answers again. A right one can have
scored 0, lost some of its cases, or got no verdict. If you kept the results, look for
`could not start the solution again` in the `output` of each run and in the errors of its cases. If you
trained on such scores, go back to a checkpoint from before they began.

**One setting has the kernel free them at once.** Somebody with `sudo` on the machine itself runs:

```bash
sudo sh -c "echo 1 > /sys/kernel/rcu_expedited"
```

- **What it costs:** the kernel uses more CPU time and power, and reacts less evenly. So leave it off
  on a machine that also does work with strict timing, such as sound or live video. The same line
  with `echo 0` turns it off.
- **It is gone after a restart.** Run it again then, or add `rcupdate.rcu_expedited=1` to the kernel's
  command line.
- **In a container** you usually can't set it, only on the machine that runs the container. If you
  have no access there, run fewer answers at once (`max_parallel`), or run them on [E2B](#e2b) or
  [Daytona](#daytona).

**Without the setting,** such a kernel frees the namespaces of about 50 starts a second, and many
verifiers start the answer once for each case. The other starts wait. That costs an answer nothing of
its time, but grading gets slow. A run that has waited for twice its `timeout`, and for 10 seconds at
least, ends with no verdict: `NoNamespaceError: could not start the solution: the kernel has no
namespace left for its sandbox`.

**On a processor other than x86-64 and ARM64 such a run still loses marks,** often all, if code of
the answer has run before. Its `output` or the error of a case then says `the kernel has no namespace
left`, so you can tell it from a wrong answer. Grade it again. The setting above prevents it there too.

### Daytona

Cloud: get a key from [app.daytona.io](https://app.daytona.io) and set `DAYTONA_API_KEY`.

Self-hosted:

```bash
git clone https://github.com/daytonaio/daytona
cd daytona
docker compose -f docker/docker-compose.yaml up -d
```

Then set `DAYTONA_API_URL` and `DAYTONA_API_KEY` for this instance.

### Docker and Apple container

Each run or session gets a throwaway container (Docker) or Linux VM (Apple container),
with no API key. Docker containers share the host's kernel, so Docker isolates less than
the VM-based providers (Apple container, E2B, Daytona).

- The default image is `python:3.12-slim`; override it with `DEEPGYM_CONTAINER_IMAGE` or
  per environment (below).
- Each sandbox is capped at 2 CPUs and 2 GB, and Docker also at 512 processes. If the machine
  that runs Docker has only one CPU, a sandbox gets that one.
- In Docker an image's `ENTRYPOINT` is the container's main program and gets `sleep infinity` as
  its arguments. It has to keep running or start that command, as a script does that ends with
  `exec "$@"`. When it ends, the container stops, and the run's error names it. In a session
  that gives no verdict before the agent's first action, and a 0 after it. If the task doesn't
  need the `ENTRYPOINT`, the line `ENTRYPOINT []` in its Dockerfile turns it off.
- A restart of Docker, for example by an update, stops the containers. The runs at work in them
  have no verdict: grade those answers again. With Docker's settings `live-restore` or
  `"bridge": "none"` DeepGym can't tell that Docker was restarted, and the answers that this cut
  off get a 0: grade them again too.
- Sessions run offline; servers inside the sandbox still work on localhost.
- In Docker, DeepGym can't grade code that an agent wrote in a session
  ([why](environments/sessions.md#writing-a-multi-turn-environment)). Take [E2B](#e2b) for that.
- Stop Apple's service with `container system stop`.

### E2B

Each run or session gets an E2B sandbox, offline by default, from E2B's default template
or the template an environment's `image` names (below).

- On E2B's default template a sandbox has 2 vCPUs and 512 MiB of memory. A template keeps
  the CPUs and memory it was built with, so a task that needs more needs a template built
  bigger. DeepGym builds one for a Harbor task that declares `cpus` and `memory_mb` (see
  [Harbor images and network](environments/importers.md#harbor-images-and-network)).
- A free E2B account runs 10 sandboxes at once and may start one a second. A Pro account runs
  100 or more and may start five a second ([E2B's limits](https://e2b.dev/docs/billing)). When
  E2B refuses one more, DeepGym waits for a place if it deletes the sandbox itself: in `dg.run`,
  `dg.run_batch`, `dg.eval`, `dg.run_episode`, the rewards and tools for trainers, `deepgym qa`
  and `deepgym screen`. A warning says once that the account is full. The wait takes nothing from
  the agent's time or a verifier's. To start fewer at once, lower `max_parallel`,
  `--max-parallel` or `--concurrency`.
- If no such run of the same process has a sandbox and no place gets free for 10 minutes, the
  wait ends with no verdict and E2B's refusal. So it does once nothing has happened in the
  process's sandboxes for 30 minutes.
- A session that your own code opens with `dg.session` or `dg.trace` doesn't wait. E2B's client
  asks four times within about a second, and then the session ends with that refusal. So does
  every run while such a session is open, since it could be waiting for that run. The same goes
  for whatever an agent's code starts, and for a rollout of verl's that has a sandbox and opens
  another. If its model calls two tools in one turn, both sandboxes wait. But once one of them has
  its place, the other one gives up after a minute in which nothing happens. Open at most as many
  sessions as your account has places. While runs wait, they take each place that gets free, so a
  session that doesn't wait seldom gets one then.
- While an episode is played, `dg.run`, `dg.run_batch` and `dg.eval` wait for as long as
  something happens in the process's sandboxes, and one minute more, since the agent could be
  waiting for them. They get their place before new episodes do. While a rollout of verl's is
  played, they don't wait.
- To play more episodes than that, call `dg.run_episode` in the threads of a pool that nothing
  else uses. `asyncio.to_thread` shares its threads with asyncio, so an agent that asks its model
  through the event loop could wait for a thread in which another episode waits for a place. An
  agent's code must not start episodes in threads of its own: DeepGym can't see who started
  those, and the episodes would wait for each other.
- A time limit of your own around `dg.run_episode`, such as `asyncio.wait_for`, counts the wait
  too. It doesn't end the episode, which goes on waiting and then takes a place.
- A Harbor run with Claude Code or Codex needs a second sandbox, for its grader. If that one has
  to wait, DeepGym deletes the agent's first, once it has read all that it needs there. You can't
  score such a session again.
- An E2B account also builds at most 20 images at once. If DeepGym has to build one, it waits for a
  place, in `deepgym check` and in a session of your own too: for as long as other builds of the
  process run, and otherwise for up to 10 minutes. If a build fails, one of the runs that waited for
  the same image builds it once more, since a step can fail by chance. If that fails too, all of
  them get the error, and the next run tries again.
- E2B streams a command's output over one long request, which can be lost while the
  command runs on, or stay open after it has ended. While a stream is open, DeepGym asks
  E2B every 5 seconds whether the command still runs. Output that is still arriving once it
  has ended, as a long one does over a slow line, is read until the stream ends, at most 15
  seconds past the command's deadline. When the stream is lost, ends there with output still
  to come, or brings nothing for 5 seconds after E2B reported the command ended, DeepGym
  asks E2B about the command's process until it ends and takes its exit code from E2B. What
  the command printed comes from a copy it keeps in the sandbox.
- A command is sent again only if it has not run: E2B never took the connection, or says
  that it could not start it. If E2B may have started it, or has not said so after 10
  minutes, DeepGym looks for it among the processes E2B reports running, and if it is not
  there, the run ends with no verdict. The exceptions are the polls a
  [CLI agent](agent-harnesses.md)'s host sends while the CLI runs and the commands of the
  [host relay](agent-harnesses.md#with-the-host-relay), which do the same when they run
  twice: one that E2B lost is sent again for up to 60 seconds, a poll only until the run
  is due to stop.
- DeepGym keeps trying for up to 10 minutes while E2B gives no news of the command. A
  question that hangs is given up after 15 seconds and asked again, and an HTTP error or a
  web page from E2B's front end is no answer. After that the run ends with no verdict and a
  "not reachable" error that names the 10 minutes. If E2B's API reports the sandbox gone or
  paused first, the run ends as a sandbox that stopped. An answer that the sandbox was not
  found counts as that only if the API agrees, or if the sandbox then gives no answer for 2
  minutes: E2B says so for a moment while a snapshot of a running sandbox is taken.
- E2B keeps the exit code of a process that ended for 30 seconds. If it no longer has it
  when DeepGym asks, the run ends with no verdict.
- In each of these cases the sandbox itself can be broken, though E2B calls it running.
  DeepGym measures that, and then it can count as one that stopped, see the
  [reward contract](training/reward-contract.md). Once the 10 minutes are over, and if
  something of the policy has run in the sandbox, DeepGym starts a plain one of its own to
  compare with, which lives two minutes at most.
- A gym's files go to E2B together, up to 1 MB in one request. If E2B refuses them, or gives no
  answer within a minute, as on a slow line, each goes alone.
- A file or a snapshot that E2B lost is sent once more when the sandbox answers again. If
  the snapshot fails then too, DeepGym deletes what E2B may have made of it.
- When E2B cannot start the grader of a Harbor run that boots from the agent's snapshot (its
  answer is a 504), DeepGym asks again for up to 10 minutes. Then the run ends with no verdict.
- When Python ends, DeepGym asks E2B once for the sandboxes with this process's label,
  `deepgym_process`, and deletes those that the process asked for, such as one whose creation
  got no answer. One that your own code still holds open stays. A snapshot that could not be
  deleted gets a last try. This takes 15 seconds at most, and Ctrl-C ends it. A process that
  is killed deletes nothing, and neither does a child that `multiprocessing` starts by fork
  or by its fork server, since Python runs no exit handlers there.
- DeepGym uses the copy whole or not at all. If E2B gives something else in its place, or
  only a part, DeepGym asks again. If it could not be written whole, on a full disk say, the
  run ends with no verdict and an error saying the command's record is incomplete, so a gap
  in the output never becomes a score.
- A command still running past its deadline is still a timeout. That includes one whose
  output a process it started still holds when E2B stops waiting, 15 seconds after the
  deadline, and stops the command's script. If E2B lost contact with it before then (its
  stream, or DeepGym's check on it), the run can end with no verdict instead, as the copy
  is then incomplete. A command still running when the sandbox's lifetime ends gets no
  verdict, unless the agent's own actions took at least half the session's time: then it
  is a judged 0, marked truncated (see
  [step rewards and verdicts](environments/sessions.md#step-rewards-and-verdicts)).
- Output that arrives after the deadline does not make a timeout by itself. Either E2B says
  that the command ran on, or the command's exit code is 124 or 137, the codes of a command
  stopped at its deadline. A command that exits with one of these by itself counts as a
  timeout too, unless its end was known before the deadline: from its stream, or from E2B,
  asked every 5 seconds. While E2B gives no answer, there is no timeout: DeepGym asks again,
  as above.

## Isolation

Every sandbox mode applies the boundaries below, for single runs and shell sessions. Use
one for anything shared or untrusted.

- **Single runs:** an answer run through the `deepgym_solution` helpers runs as a separate
  Linux user that can't read the judge's files, touch the judge's process, or write to its
  output, with no network. The tests of SWE-bench Pro and of image-based repo tasks
  run the patched code as root inside the sandbox. Only plain
  data crosses back to the verifier (see [verifiers](authoring/verifiers.md)).
- **Sessions:** [Harbor VM mode](environments/sessions.md#harbor-sessions) follows the
  image user and task network. Other agents run as an unprivileged user in a loopback-only network
  namespace, and verifiers as another user, from a file only that user can read (see
  [sessions](environments/sessions.md)). Setup refuses an image where anyone but root can
  change a folder on root's PATH (`/usr/local/sbin` to `/bin`), a folder above one, or a
  program in one. First it gives root what belongs there to another account, as Yarn does in the
  official Node images 18 to 25, and closes what root's own group can write to. It leaves these as
  they are, and refuses the image: what the agent itself owns or, if it is in root's group, can
  change through it, what another group or everybody can write to, what only its owner or its
  group can read or run, and a program with the setuid or setgid bit, such as `at`. E2B ends
  every template build by opening `/usr/local` to every user, so
  each E2B sandbox takes group and other write access off `/usr/local` and those folders
  as it boots, including root-owned programs linked from the PATH.
- **Network:** Docker is offline. Modal and E2B are offline by default. Apple container
  doesn't block egress, and Daytona, though it blocks the network, serves its toolbox API
  (run any command as its sudoer) on loopback, so on both DeepGym gives untrusted code its
  own offline network namespace; that needs util-linux in the image, and a judge run fails
  rather than run online without it. A session whose environment sets
  `cli_provider_egress` on Modal and E2B can reach the model API hosts only, and
  untrusted code gets the same offline namespace (see
  [agents](agent-harnesses.md#cli-isolation-and-its-exposure)). Harbor tasks have
  [separate network settings](environments/importers.md#harbor-images-and-network)
  for the agent and grader.
- **Locally:** the answer runs under `sandbox-exec` (macOS) or `bwrap` (Linux) and can
  read only its own run's files and what programs need: the parts of the operating system,
  of Homebrew, MacPorts and Nix, and of the Python that runs DeepGym, and on Linux the whole
  folder of a program below `/usr/local`, such as `/usr/local/go`, if a link in
  `/usr/local/bin` leads to the program. Such a folder stays hidden if the environment,
  DeepGym's Python, your home directory, or the script or folder that you started DeepGym
  from lies in it. The answer can't read the
  files of its own environment, wherever they lie, nor your home directory, temp directories
  (another run's verifier), daemon sockets or any deepgym package. On macOS it can't
  signal anything outside its sandbox, its judge included. macOS has no way to contain a
  child that detaches, so there the answer never starts subprocesses and
  `run_solution(..., allow_subprocess=True)` ends the run with no verdict: run such
  environments on Linux or a sandbox provider. macOS also lets any process read the
  environment another of your processes started with, so a local answer can read API keys
  exported in the shell that started DeepGym; DeepGym warns once when it holds any,
  naming each variable whose name contains `KEY`, `TOKEN`, `SECRET`, `PASSWORD` or
  `CREDENTIAL` (any letter case). Keep
  keys out of that shell, or use Linux or a sandbox provider, for untrusted code. Where
  neither sandbox works, local runs
  refuse unless you set `DEEPGYM_ALLOW_UNSANDBOXED=1`.
  `DeepGym(mode='local', confine_local_judge=True)` also runs each whole judge inside the
  local sandbox, for verifiers that might run code in-process; `deepgym qa --mutants`
  uses it. Sandboxes don't nest, so the answer then runs as plain child processes that
  can read the judge's files: use it only for code that isn't adversarial, such as
  mutants of a reference.

Each provider is one folder in `src/deepgym/sandboxes/` implementing a small `Sandbox`
protocol (run a command as root, upload a file, delete). Adding one also means
registering it in `src/deepgym/sandboxes/__init__.py` and in `RunMode` in
`src/deepgym/console/schemas.py`. If the provider takes several files in one request, write
`upload_together` too. Without it, a gym's files go there one by one.

## Per-environment images

Set `image` on an environment, or in its `metadata.json`, to boot its sandbox from an image
with the task's dependencies already installed:

```python
from deepgym import Environment

env = Environment(task=..., verifier_code=..., image='python:3.11-slim')
```

- Docker, Apple container, Modal and Daytona pull it from a registry; E2B treats it as a
  template id. On Daytona a `snapshot` wins.
- If you have a Dockerfile, build it first: `build_image('docker', Path('my-image'))` from
  `deepgym.sandboxes` builds the one in the folder `my-image`, and returns what `image` takes. Put
  `'apple'` or `'e2b'` in place of `'docker'` for Apple container or E2B. Modal and Daytona need the
  image in a registry.
- E2B itself gives a sandbox nothing of what its image sets with `ENV`, such as a `PATH` of its
  own. DeepGym takes it from a file in the template, which its own builds write. In a template
  that you build yourself, write it with a last step as root:
  `RUN cat /proc/$$/environ > /etc/deepgym-image-env`. `HOME`, `USER`, `LOGNAME`, `MAIL`,
  `PWD` and names that start with `E2B_` in it don't count, as E2B sets those. Without the file the
  tests of a repo task get none of these variables. If they fail, the run's `output` says so.
- What an image exports in a start file of root's login shell, such as `/etc/profile`, reaches the
  commands on E2B without such a step. A sandbox reads these files once, as it starts. The tests of a
  Harbor task get [only a part of it](environments/importers.md#what-the-tests-get-of-the-image).
- The image must run as root and have python3, bash, useradd, util-linux (setpriv, unshare,
  nsenter, mount) and GNU coreutils. The official `python` images do; plain `debian` and
  `ubuntu` images lack python3. An Alpine image needs
  `RUN apk add --no-cache bash coreutils python3 shadow util-linux`. On Ubuntu 18.04, setpriv is
  a package of its own, `setpriv`.
- If the Dockerfile of such an image names another `USER`, put `USER root` right below its last
  `FROM` and take out the `USER` lines after it. A line that a message of DeepGym advises, such as
  `RUN chmod o+x /root`, goes below `USER root` too. If the image isn't yours, write a Dockerfile
  that starts with `FROM` and its name and then says `USER root`. What was installed for that user
  alone, as `pip install` does after `USER dev`, is then missing for the agent and the tests. In
  Docker, an image-based repo task runs as the image's own user, so it needs none of this.
- The image's python3 must be 3.8 or later, or 3.7 or later for a Harbor task. Give it its whole
  standard library, which Debian's `python3-minimal` lacks, in a place that every user can read.
  If a run needs more of it than the image has, the run ends without a score, before the agent's
  first command, and says what is missing.
- The agent has an account of its own, `dgagent`, except in
  [Harbor VM mode](environments/sessions.md#harbor-sessions). Most images close root's home to
  other accounts. So a program that an installer put there, such as uv in `/root/.local/bin`, is
  `command not found` for the agent, although the folder is on the image's `PATH`. Other programs
  look for their packages in the home of who runs them. So the agent's cargo doesn't find the
  crates that your Dockerfile got as root, and it has no network to get them again. The `stderr`
  of the result names such folders and the lines that your Dockerfile needs, mostly
  `RUN chmod o+x /root`, which opens the way. uv, bun, Node from nvm and what `go install` made
  need no more. The others also need the variable for their folder:
  - `ENV RUSTUP_HOME=/root/.rustup` for cargo and what else rustup installed.
  - `ENV CARGO_HOME=/root/.cargo` for crates. For cargo 1.65, which Debian 12 has, also add
    `RUN git config --system --add safe.directory /root/.cargo/registry/index/github.com-1ecc6299db9ec823`.
    Crates from a git repository don't work with it there. Take another version for them.
  - `ENV GOMODCACHE=/root/go/pkg/mod` for modules of Go 1.15 or later.
  - `ENV COREPACK_HOME=/root/.cache/node/corepack` for pnpm and yarn that corepack got.
  - The one of any other tool, which the `stderr` doesn't name, such as
    `ENV VOLTA_HOME=/root/.volta`, `ENV ELAN_HOME=/root/.elan` or
    `ENV PLAYWRIGHT_BROWSERS_PATH=/root/.cache/ms-playwright`.

  The agent can't write to these folders. So `cargo install` needs `--root`, and `go install`
  needs `GOBIN` if the image sets `GOPATH` to such a folder. A ready image gets these lines in a
  Dockerfile that starts with `FROM` and its name. The agent can then also open other files in
  root's home that their own mode doesn't close to it, so keep nothing there that it must not see.
- On Daytona the image's default user may instead be a passwordless sudoer, as on
  Daytona's own snapshots: `DeepGym` and `AsyncDeepGym` both run the judge as root
  through sudo. A judge that would run as the solution's own user ends the run without a
  verdict before the solution starts.
- Root in the sandbox runs the image's binaries, so only use images you trust. What the
  HTTP API accepts is in [the API server](api-server.md) docs.
- Docker, Apple container and E2B can build a Harbor task's `environment/Dockerfile`.
  E2B can also turn a Harbor registry image into a template in the cloud
  (see [importers](environments/importers.md#harbor-images-and-network)).
