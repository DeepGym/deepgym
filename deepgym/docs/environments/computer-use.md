# Computer use

This page covers desktop environments: how an episode runs, the actions an agent can
take, seeded variants, how verifiers score the result, and how the desktop is locked
down. For Linux, install `deepgym[e2b-desktop]` and set `E2B_API_KEY`, or install
`deepgym[daytona]` and set `DAYTONA_API_KEY`. Choose the provider explicitly.
On a backend without a desktop, `Session.start` raises `IncompatibleTaskError`
(`incompatible_task`, no verdict). [Windows desktops](#windows-desktops) need Daytona.

## An episode

A computer-use environment starts an Xfce desktop, runs a setup script, and hands
the agent a screenshot. Actions are clicks, typing, keys, scrolls and drags in
screenshot pixels. The verifier runs in the same sandbox and checks what the
agent changed (saved app state, files), never pixels.

```python
from deepgym import Action, DeepGym, load_environment

dg = DeepGym(mode='e2b')
env = load_environment('settings_tabs')

with dg.session(env) as session:
    obs = session.start()                     # obs.screenshot is a base64 PNG
    while not session.done:
        action = my_agent(obs)                # e.g. Action(action_type='click', x=376, y=121)
        obs, reward, done = session.step(action)
    result = session.score()
print(result.score, result.output)            # "3/3 changes made"
```

Or in one call: `trajectory, result = dg.run_episode(env, my_agent)`. To keep the episode
as training data, record it with [`dg.trace()`](../traces.md).

### E2B templates

E2B boots the `desktop` template at 1024 by 768 pixels. The sandbox is offline, so
setup can serve a local app on loopback. For a task that needs extra software, set
`image` to the ID of an E2B template with it installed. A Daytona `snapshot` does
not select an E2B template. Keep Xvfb, Xfce, D-Bus, xdotool and scrot installed
and let DeepGym start the display. The built-in browser tasks also need Chromium or
Google Chrome and curl. Closing the session deletes the sandbox.

The agent's own user runs the display, the session and the input tools on E2B, so the agent
can break them, as an administrator can break a [Windows desktop](#windows-desktops). A
click, key or screenshot whose command fails or doesn't finish in time, and a screenshot that
prints no whole PNG, are [desktop failures](#desktop-failures).

## Actions

| `action_type` | Arguments |
|---|---|
| `click`, `double_click`, `right_click`, `move` | `x`, `y` |
| `drag` | `x`, `y`, `to_x`, `to_y` |
| `scroll` | `x`, `y`, `content` (`up`, `down`, `left` or `right`), `amount` |
| `type` | `content`: the text |
| `key` | `content`: a key chord such as `ctrl+s` |
| `screenshot`, `wait` | `wait` takes `amount` in seconds |
| `done` | Ends the episode. |

Computer-use environments allow only these GUI actions by default, so the agent can't
skip the interface with a shell. An action the environment doesn't allow, or one the
desktop rejects (an unknown key name, say), raises `ActionError`.

A `type` action gets more time than the step timeout (`timeout_per_step`): as much again
as the provider's typing may wait for its text. That is up to 12 ms per character on E2B,
xdotool's delay between keystrokes (xdotool 3, which E2B's desktop template installs,
waits half of it), and 13 ms on Daytona, the longest its typing waits for one character
(an Enter). On E2B the text travels as one command-line argument, so it holds about
130,000 ASCII characters, fewer with apostrophes or non-ASCII ones; a longer text is the
agent's judged 0.

### Desktop failures

A desktop failure is one under a click, key, type or screenshot that something in the
sandbox could have caused:

- On E2B, a display command that fails or doesn't finish in time, or a screenshot that
  prints no whole PNG. E2B's own failures (a connection error, a refused key or rate, a
  sandbox it can't reach) are the provider's. A sandbox that is
  [measured to be broken](../training/reward-contract.md#infrastructure-or-policy), such as
  one that gives no answer for 10 minutes and still none once a fresh one works, counts as
  one that died: once an action of the agent's has run in it, that is its judged 0 too,
  `policy_sandbox_failure`.
- On Daytona, a computer-use call that fails or doesn't finish in time: a 502, a read that
  timed out, a stopped sandbox, an error from its daemon. A connection never made, and
  Daytona refusing our key, payment or rate (401, 402, 403, 429), are the provider's.
- On Windows, as on Daytona, but such a refusal is the agent's once an action of its was
  delivered: an administrator can run a toolbox of its own that answers with those statuses.

While the session starts, the desktop and its first screenshot included, a desktop failure
has no verdict, and it has none until the agent's first action is sent: a `wait`, a
`screenshot` or `done` sends nothing. From then on it is the agent's judged 0,
`desktop_action_failure`: what the agent types or starts can hang or break the desktop, so
a failure it may have caused can't be allowed to hide its own 0. The difficulty gate of
`deepgym screen` counts it as unknown, not as a miss. The provider's own failures, and an
eviction that Daytona's records show, have no verdict.

## Tasks and variants

The built-in desktop tasks are `signup_form`, `todo_list`, `settings_tabs`,
`expense_sheet` and `file_manager`. Each has 8 seeded variants (different names, values,
files) so a policy can't memorize one answer: `load_environment('todo_list', variant=3)`.
The count is in `list_environments()` under `variants`.

## Scoring

Verifiers split checks into *progress* (the changes the task asked for) and *guards*
(work was saved, nothing else broke, no duplicate rows). The score is 1.0 only when every
progress check passes and every guard holds, and 0 otherwise, so neither doing nothing,
clicking Save on untouched state, nor doing part of the task earns reward. The share of
progress checks passed is in `metrics['pass_fraction']`.

Each task ships a `reference_actions.json` with one scripted episode per variant.
With `--mode e2b` or `--mode daytona`, `deepgym qa` replays it and runs agents that
quit at once, use every action or act at random. Each of these must earn nothing. See the
[QA gate](../authoring/qa-gate.md).

## Isolation and lockdown

- The desktop session and every app it starts run as an unprivileged user with no
  network and no sudo, separate from the verifier's user, so anything the agent starts
  from the GUI can't reach root, the internet or the score. On E2B the same user
  runs Xvfb, captures screenshots and sends input. No VNC server is started.
  On Daytona, Xvfb, x11vnc and the input service run as the default user.
  Setup scripts don't get sudo on either provider.
- Before setup runs, the lockdown removes the known ways out of the GUI: terminals, run
  dialogs, browser devtools, Thunar custom actions and "Open With" launches (custom
  commands included). That list can't be complete, so it is defense in depth; the
  boundaries above don't depend on it. Chromium runs under a root-owned managed policy
  that turns DevTools off and blocks `chrome://`, `file://` and similar URLs.
- DeepGym checks the lockdown before starting the desktop and checks who runs the
  session after startup. A missing helper, a desktop already running or a session
  owned by the wrong user raises `SandboxError`.

## Windows desktops

`os='windows'` runs an episode on a Daytona Windows desktop. Each episode boots a fresh
sandbox from the environment's `snapshot` and deletes it at close, and the same
`dg.session()`, computer-use agents and runners drive it.

Not run live yet: this backend has not run on a live Windows sandbox. Everything below is
checked against a stand-in for Daytona, built from Daytona's Windows behavior as measured on
2026-10-19.

```python
env = ComputerUseEnvironment(
    task='Save the report as C:\\deepgym\\report.txt',
    os='windows',
    snapshot='my-app-windows',            # a Daytona Windows snapshot with the app in it
    setup_script='Start-Process notepad.exe',  # PowerShell, in the desktop session
    final_verifier_code=VERIFIER,         # Python, run in a Linux sandbox of its own
)
```

What works:

- GUI actions only. Keys use Daytona's names: a lone key is pressed, a chord such as
  `ctrl+s` is a hotkey, and a name Daytona doesn't know raises `ActionError` before it is
  sent, since Daytona's Windows daemon would ignore it. A drag is the desktop user's own
  press, moves and release, run in the desktop session: Daytona's own drag drew nothing in
  the Windows app tried.
- `setup_script` is Windows PowerShell 5.1, run as the desktop user, elevated, in its
  session, from the work directory `C:\deepgym`. It runs as a scheduled task, so a long
  setup outlives any one request, and what it starts stays on screen after it ends. An app
  that ends its own session (a trial that closes after 20 minutes, say) can be relaunched
  by a watcher that the setup script starts.
- `files` go to `C:\deepgym`, which the desktop user may change. Their paths are read as
  Windows paths, so `\` separates folders as `/` does and a drive letter is refused. At
  start the desktop user's TEMP is pointed at its own folder: Daytona's image points it at
  SYSTEM's, which an unelevated app can't write.
- A command, upload or download that Daytona drops (a 502 or 503 from its proxy, or a
  connection that broke) is sent again for up to 5 minutes. Clicks, keys and screenshots
  are sent once, so the desktop starts no sooner than 20 s after the sandbox was made, past
  the request Daytona drops most often, about 12 s after boot.
- The sandbox's network is blocked: a Windows environment can't ask for egress, which needs
  bash or cli. Before the agent acts the session checks it from inside, and if a connection
  to a public address goes through, the session is refused, with no verdict.

Scoring: `score()` stops the agent for good (every local account is disabled, its sessions
logged off and what it still runs killed), packs `C:\deepgym` with tar.exe, and restores the
archive in a fresh Linux sandbox from Daytona's default snapshot, where the final verifier
runs exactly as in a Linux session: as its own user, offline, with `deepgym_solution`. So the
verifier, its files and its answer key never enter the Windows sandbox, and the capture is
never unpacked on the host. A folder link (a junction or a folder symlink) in the work
directory fails the capture, since tar.exe would follow it out, and so does an archive over
256 MiB. The grader unpacks it with Python's own gzip and tar readers, one parser for the
checks and the unpack: it refuses any link, device or path out of the work directory, and
anything after the tar or its one gzip member. As it reads each header, before anything is
built from it, it also refuses what would take its memory, disk or folders past the limits,
a truncated 0: more than 100,000 files and folders or 1 GiB, a sparse file, a global pax
header, a negative size, over 256 KiB of headers for one file, anything listed before its
folder (tar.exe lists a folder first), and a path longer than Linux takes (a name over 255
bytes, say). It keeps no list of the folders it made, so deep or many folders take it no
memory. The grader readies its empty work directory before the archive is sent, so all it
does before the archive arrives is its own. Python's tar reader runs those header checks from
private methods that its security releases have changed, so before it reads the archive the
grader makes sure its python3 applies them. Call `score()` once, after the last step: it
doesn't end the episode, so `dg.session()` still takes a later step (`dg.trace()` refuses one
once a `score()` has returned), and a later `score()` grades the capture an earlier one
restored, if one did and no later step failed. Keep inputs the verifier doesn't need outside
`C:\deepgym` (in the snapshot, say): the capture packs the whole folder.

Failures and verdicts. A click, key or screenshot follows the rule of every
[desktop](#desktop-failures): a failure under one that something in the sandbox could
cause, a drag that outruns its step included, is the agent's judged 0 once its first action
is sent. For the capture, the agent
has acted once a step of its is on the record, the rule Linux's grading uses: `done` and
`wait` are steps, an action the environment rejects is not. Until then a failed capture has
no verdict. A record that the sandbox stopped, but for an eviction, changes none of that.
After it:

- A failed capture is the agent's judged 0 (`policy_sandbox_failure`), marked `truncated`
  when it passed a bound, and so is a failure taking or unpacking its archive in the grader,
  since the archive is the agent's. The grader's own failures have no verdict, as in Harbor's
  grading: one that can't start, one that fails before the archive is involved, a command
  its image lacks (commands resolve only on the trusted system folders, never in the work
  directory the archive fills), and a python3 that doesn't apply the unpack's checks.
  `score()` raises them as `GraderSetupError`, and every caller gives them no verdict: the
  session's own rule (`failure_result`), verl's tool and `deepgym screen`.
- A provider failure under the capture is the agent's judged 0 too
  (`capture_provider_failure`), where a Linux session's grading gives it no verdict: on its
  desktop because the agent is an administrator there and can break Daytona's toolbox, the
  network or the disk, and in the grader because the archive it takes and unpacks is the
  agent's. Its own name, as `desktop_action_failure`'s, lets a provider outage (many runs
  failing at once) be told from one agent's doing, and the difficulty gate of
  `deepgym screen` counts it as unknown, not as a miss.
- An eviction that Daytona's own records show stays the provider's, with no verdict, as on
  Linux.

That capture rule is stricter than a Linux session's, whose agent user can't reach Daytona's
toolbox, and should be revisited if the desktop ever runs as a standard user.

Known limit: the final verifier runs on Linux, so it can't use Windows or a Windows app to
judge the work. A check that has to open the saved file in the app that made it, or run that
app's own tools on it, can't be written for a Windows session.

What Linux guarantees and Windows can't:

- An unprivileged agent. The desktop runs as the administrator account Daytona's image logs
  on, so setup and anything the agent starts can do anything SYSTEM can in the sandbox,
  Daytona's toolbox and the capture's paths included. Running it as a standard user would
  need another account logged on in the image and the toolbox fenced off on loopback, which
  hasn't been built. Hence the judged 0s above for provider failures under the capture.
- A locked-down desktop. Terminals, Run and PowerShell are a click away, so an agent can
  leave the GUI.
- A loopback-only network namespace. Daytona's `network_block_all`, set as for Linux, is
  the only boundary. It is checked at the start, but if Daytona keeps it inside the VM, the
  administrator agent can lift it later; neither has been checked live.
- A live verifier. It sees the work directory and the reply, not the registry, other folders
  or a running app. Step verifiers, `setup_code`, `root_service_start` and `volumes` are
  refused.
- A stop that ends all the agent started. A service or task it registered (as SYSTEM, LOCAL
  SERVICE or NETWORK SERVICE) survives the stop and can still change the work directory, the
  archive or tar.exe before the capture comes back.
- Traces don't list the files an episode changed.

Snapshots: Daytona snapshots a Windows VM only while it is stopped, and refuses a running
one. Build the image on a sandbox that isn't ephemeral, then
`deepgym.sandboxes.daytona.save_snapshot(sandbox, name)` stops it and snapshots it.
Stopping `windows-large` took 36 s, and a sandbox from the snapshot boots in about 6 s.

## Training

verl's multi-turn agent loop runs computer-use episodes with one sandbox per rollout and
returns screenshots to the model as images. See [verl](../training/verl.md#multi-turn-agents).
