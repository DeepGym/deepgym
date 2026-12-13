# Build a gym with Claude Code or Codex

Point the builder at a repository with history, a dataset with recorded resolutions,
or an app's workflow records and docs. Install DeepGym and sign in to the CLI you select.
Run on macOS or Linux (including WSL). Use a local checkout or export for sources
the agent cannot reach over the network.

```sh
deepgym build ./repo --agent claude
deepgym build ./workflow-export --agent codex --headless --out ./workflow-build
```

The default opens Claude Code in your terminal. Codex builds only with `--headless`
(see [Agent sandbox](#agent-sandbox)). The builder creates a new workspace outside
the source. From inside the source directory, the default is a new sibling.
The agent receives the source path or HTTP(S) URL and a packaged authoring guide.
Builds request `max` effort from Claude Code and `ultra`
from Codex. Choose a Codex model that supports `ultra`. DeepGym
sets no turn limit or wall-clock timeout on the authoring session.
The agent writes the gym under `envs/<name>/` and records the historical evidence
in `SOURCE.md` at the workspace root, beside `envs/`. For a repo task, review
the before revision, the later human fix and what the solver could see at the time.

The CLI runs in its own process group, and DeepGym kills that group when the CLI exits.
That does not stop a shell command that is still running: both CLIs start each command
in a process group of its own. Such a command can still write to the workspace. DeepGym
then copies the gym and `SOURCE.md` into a new folder beside the workspace, named like
`WORKSPACE-gym-XXXX`. No agent command can write to that folder, so it is out of reach
of a command that kept running. DeepGym prints the gym path there and runs QA on it.
Review and approve that copy, not the gym in the workspace.
QA uses Docker by default. `--mode local` runs the authored verifier and any
multi-turn actions as your user. Use that mode only with inputs and code you trust.
For coding deliveries, the builder exits 0 when QA passes with a deterministic reference,
a zero-reward empty answer, a zero-reward shortcut in `controls/must_zero/` and a nonempty
`SOURCE.md`. Core QA requires the authored `must_zero` shortcut to change a
measured outcome from a repeatable starting state. The builder also installs
regression controls in `controls/must_fail/`. For repo patches these exercise the
unchanged pre-fix files and a valid comment-only or blank-line edit. Every replay
of either probe must earn zero within QA's tolerance, with a verdict and no
`error_type`. These probes supply no designated shortcut coverage.
The builder also runs independently applicable partial reference hunks as
`must_fail` controls. If one hunk contains the whole fix, separate edit blocks
within it are tested when they produce a partial fix. Partial fixes may earn
partial credit and must score below full marks.

For a matching scaffold interface, the builder gets its standard wrong answers
from the installed package and runs them as `must_zero` controls. For example,
it still tries `return len(values)` on the stock repo-patch task if the
workspace's copy has been replaced. The author must supply a qualifying shortcut
of their own or retain the matching scaffold control. A package-generated fallback
alone cannot satisfy that requirement.
For native repo patches, each reference replay must execute fixed code and
provide graded cases or a real test-driver exit status. The builder also grades
behavioral mutants of the fixed Python files as native diffs. For example, two
inputs can let `min(len(values), 1)` solve a run-length task. A surviving mutant
fails the gate and its description identifies the missing distinction.
Python function and script answers also undergo mutation testing. Multi-turn
gyms face busy and random agents.
Unavailable evidence is inconclusive. An agent-created `approval.json` fails the build.
Anything that looks like Git metadata also fails it: an entry named `.git`, `HEAD`,
`commondir` or `config.worktree` in any letter case, or a `gitdir:` pointer file,
anywhere in the gym or directly in `envs/` or the workspace root. Every Git directory
holds `HEAD`, so a planted repository cannot avoid the check, and a later Git command or
Git-aware shell prompt there would run its config. The check runs before QA copies the
gym or writes to it.
Review the citations to confirm they support the task. QA does not measure difficulty.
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
lists the uncovered output and exits **3**. Review `verifier.py` and add discriminating
`must_zero` controls before approving. For a single-turn answer it reports
`Missing: mutants_killed` and exits 2.
The command exits 1 for a failed gate or agent error, 2 for other skipped or inconclusive
evidence, and 64 for invalid command-line usage, which includes an agent or build mode the
builder refuses. The workspace remains available after failure.

Stopping a `--headless` build stops its agent. Ctrl-C, SIGTERM, SIGHUP (a closed terminal) and
SIGQUIT each kill the CLI's process group and end the command with exit code 130. A signal
the command was started to ignore stays ignored: a build under `nohup` goes on when its
terminal closes. SIGKILL gives the command no chance to stop its CLI, which then keeps
running until you stop it. An interactive CLI holds the terminal, so Ctrl-C, a quit and a
closed terminal reach it directly. SIGTERM to the command of an interactive build still ends
the command and leaves its CLI running.

A passing gate means the automated checks passed. A verifier can recognize near-reference
mutants by their text and grade them more strictly than other answers. Mutants are a
finite set. A verifier that checks only a sum, a count, or a key set can still pass
while accepting the wrong values. The builder never approves a gym. A person must
read `verifier.py` before running `deepgym qa --approve`.

### Agent sandbox

The builder starts a CLI only in a sandbox the agent cannot widen: writes stay in the
workspace, its shell reaches the source host at most, and the commands it runs never get
the provider key. The CLI starts in the new workspace. DeepGym passes ordinary runtime
and login settings and at most one provider key for the selected CLI. Existing CLI login
files are available. Neither sandbox limits what a command can read, so run in an
account whose readable files the agent may inspect.

- **Claude Code** gets the same sandbox in a terminal and headless. It starts without
  your user, project and local settings, so their hooks, permission rules and MCP
  servers do not apply, and neither does a model or login helper set there. Its shell
  sandbox is required, with no unsandboxed fallback. Shell writes are limited to the
  workspace and Claude's temporary area, and a host other than the source host is
  refused without asking. The file tools read a local source and edit the workspace
  without asking, and refuse to write anywhere else. The builder allows scaffolding
  and QA commands, and Git log, show, ls-tree and rev-parse. Claude Code keeps the
  provider key for its own requests and removes it from its shell, hook and MCP
  processes. Tested with Claude Code 2.1.334. An older release may ignore the two
  settings that refuse other hosts and outside edits, and ask you instead.
- **In a terminal**, Claude Code first asks whether you trust the workspace folder,
  and its default answer is no. Inside a Git repository that question covers the whole
  repository. Claude Code then asks you before any command the builder did not allow,
  before a file tool reads outside the workspace and the source, and before an edit to
  a file that Git or Claude Code would later run or load from the workspace, such as a
  Git hook or `.mcp.json`. A command you approve still runs in the sandbox. Headless,
  all three are refused. The agent cannot write Claude Code settings files in either
  mode. The sandbox holds the agent, not you: a command you type after `!` runs
  outside it.
- **Git history.** A repository's config can name programs that Git log and show
  run. For a local source inside a Git repository, the builder clones that
  repository without a checkout or submodules into a temporary folder, which it
  removes when the CLI exits. The clone writes its own config. Claude's Git
  commands are pinned to that clone, and Claude cannot change directory, so Git
  never starts in the source's working tree. For an HTTP(S) source, Claude may
  `git clone -- URL` and change directory into the clone. In every case the Git
  commands turn off fsmonitor, external and submodule diffs, textconv and
  signature programs, ignore system and global Git config and never fetch missing
  objects. Git diff is not allowed, because comparing a working tree runs a
  repository's filter drivers, and `--output` is denied, because it writes files.
  For an HTTP(S) source Claude may also run
  `curl -fsSL --proto =http,https -- URL` and WebFetch on the source host.
- **Codex** builds only with `--headless`. Its terminal UI always loads your own
  Codex config, command rules and MCP servers, and no option leaves them out. Each
  one opened the sandbox when we tried it: a command your rules allow ran with no
  sandbox, a config table added a writable folder, and an MCP server started outside
  the sandbox. A command you approve there runs with no sandbox too. The headless
  command leaves your config and rules out. It uses a permission profile that makes
  the workspace its only writable root; its temporary directory is the workspace's
  `.tmp`. Its shell has no network for a local source. For an HTTP(S) source, Codex's
  network proxy allows only the source host. Its shell gets only the path, home,
  temporary directory and workspace QA settings. Tested with Codex 0.172.0.

The source URL must name one host: a DNS name or a literal IP address, with no
wildcard or user info.

Inside the CLI, in a terminal too, `deepgym qa envs/NAME --mode MODE` asks the parent
builder to check that gym with the selected backend. The child saves preview
reports in `qa/` in the workspace. The parent holds the backend credentials and
reruns the gate after the CLI exits. Any build with `--mode local`, headless or
interactive, requires `--unsafe-local-qa`. This runs the agent-written verifier and
multi-turn actions as your host user, during authoring and in final QA, with
access to your files and credentials. Use this option only with trusted code.

In headless mode, DeepGym saves the CLI's stdout events as an ungraded authoring
trace. Open its printed trace ID in the DeepGym UI. Events can contain source
data and tool output. DeepGym redacts the supplied key, including its base64, hex
and percent-encoded forms and copies split over lines or strings, and the source
URL's query and fragment. It also redacts values that look like credentials:
known token prefixes, URL passwords, private keys, and `.env` or config entries
with a secret name or a random-looking value. The CLI manages its own history. Interactive sessions use the CLI's normal terminal and
history. QA reports are also available in the DeepGym UI. Review the provenance and
grader before approving a gym. [QA controls](qa-gate.md) · [Approvals](approvals.md)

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
choose another folder). The DeepGym UI reads the records through its
[build routes](../console.md#builds). A record is written when the build starts and again
as it goes on: the source, agent and mode, the workspace, the gym the agent left, the copy
the gate checked and the gate's report. A headless build also keeps the CLI's stdout events
there as they arrive.

| Status | Meaning | Exit code |
|---|---|---|
| `running` | The agent is writing, or the gate is checking | |
| `gate_passed` | The gate passed | 0 |
| `gate_failed` | The gate failed, or the gym the agent left could not be read, copied or checked: a link or a pipe in it, a file it may not read, Git metadata, an approval file, a stale builder control, a support file outside it, or files its own verifier changed during QA | 1 |
| `gate_inconclusive` | The gate could not decide, or was skipped | 2 or 3 |
| `gate_not_run` | The QA backend failed before the gate reported: its client, SDK, sandbox, provider or network (no Modal SDK, Docker down, no Daytona key, a dropped connection); `error` says which. There is no verdict | 1 |
| `agent_crashed` | The agent stopped without leaving exactly one gym, so the gate did not run | 1 |
| `interrupted` | The build was stopped before the gate reported | 130 |

Once the gate has reported, the build keeps the gate's status whatever happens after: an
error saving the QA report, or Ctrl-C, changes only the exit code and the error.

Ctrl-C writes `interrupted` before the command exits with 130. In an interactive build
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
whole, as do the source, agent, mode and workspace that a rerun reads. Two copies are not
redacted: the `<id>.log` of a build started from the DeepGym UI, which holds what the
command printed and what the agent CLI printed on stderr, and from which a rerun reads why
a build did not start; and the gate's report as the build also saves it with the QA
reports in `~/.deepgym/qa/`, which `deepgym qa` writes whole and the QA pages read.

If the record cannot be written when the build starts, the build stops before the agent
starts. A later write that fails is reported once on stderr and the build goes on.
