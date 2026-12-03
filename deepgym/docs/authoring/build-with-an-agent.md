# Build a gym with Claude Code or Codex

Point the builder at a repository with history, a dataset with recorded resolutions,
or an app's workflow records and docs. Install DeepGym and sign in to the CLI you select.
Run on macOS or Linux (including WSL). Use a local checkout or export for sources
the agent cannot reach over the network.

```sh
deepgym build ./repo --agent claude
deepgym build ./workflow-export --agent codex --headless --out ./workflow-build
```

The default opens the agent in your terminal. The builder creates a new workspace outside
the source. From inside the source directory, the default is a new sibling.
The agent receives the source path or HTTP(S) URL and a packaged authoring guide.
Interactive and headless builds request `max` effort from Claude Code and `ultra`
from Codex. Choose a Codex model that supports `ultra`. DeepGym
sets no turn limit or wall-clock timeout on the authoring session.
The agent writes the gym under `envs/<name>/` and records the historical evidence
in `SOURCE.md` at the workspace root, beside `envs/`. For a repo task, review
the before revision, the later human fix and what the solver could see at the time.

The CLI runs in its own process group. When it exits, DeepGym kills that group, so no
process the agent started keeps running. DeepGym then copies the gym and `SOURCE.md`
into a new folder beside the workspace, named like `WORKSPACE-gym-XXXX`. The agent
cannot write to that folder. DeepGym prints the gym path there and runs QA on it.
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
For non-coding multi-turn deliveries, the builder has no independent check that the
verifier rejects a plausible wrong artifact. For example, a ledger report can preserve
the grand total while assigning amounts to the wrong accounts. Even when all authored
controls pass, the builder reports `INCONCLUSIVE`, lists the uncovered output and exits
**3**. Review `verifier.py` and add discriminating `must_zero` controls before approving.
The command exits 1 for a failed gate or agent error, 2 for other skipped or inconclusive
evidence, and 64 for invalid command-line usage. The workspace remains available after failure.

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

### Headless permissions

Both CLIs start in the new workspace. DeepGym passes ordinary runtime and login
settings and at most one provider key for the selected CLI. Existing CLI login
files are available. Run in an account whose readable files the agent may inspect.

- **Claude Code** uses `acceptEdits` and requires its shell sandbox, with no
  unsandboxed fallback. Shell writes are limited to the workspace and Claude's
  temporary area. The builder allows scaffolding and QA commands, and Git log,
  show, ls-tree and rev-parse. Claude Code keeps the provider key for its own
  requests and removes it from its shell, hook and MCP processes.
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
- **Codex** uses a permission profile that makes the workspace its only
  writable root; its temporary directory is the workspace's `.tmp`. Its shell has
  no network for a local source. For an HTTP(S) source, Codex's network proxy
  allows only the source host. Its shell gets only the path, home, temporary
  directory and workspace QA settings.

The source URL must name one host: a DNS name or a literal IP address, with no
wildcard or user info.

Inside either headless CLI, `deepgym qa envs/NAME --mode MODE` asks the parent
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

## History-backed example

DeepGym's pass@k change added a test for ten samples, three successes and two
draws. The human key is `1 - 21/45`. The builder test uses this recorded case
and the single-draw case from the same change. Its shortcut returns the
single-draw success rate for every value of k. A fake CLI writes the gym, and
the real local gate checks both the reference and the shortcut.
[Source change and tests](https://github.com/DeepGym/deepgym/commit/3a5f086e950453e56389d8c5f673b007f7900e96)
