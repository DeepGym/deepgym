# How verifier isolation works

A solution comes from a policy you don't trust, so the verifier (the judge) never runs it
in its own process: it reaches the solution only through the `deepgym_solution` helpers, and
everything below holds for a verifier that uses them. Tasks that run the answer next to
their tests (SWE-bench Pro, image-based repo tasks, Harbor, BigCodeBench) are isolated by
their sandbox instead; see
[importers](../environments/importers.md#repo-terminal-and-cybergym-tasks-need-a-sandbox). This page
shows the boundary: what crosses it, what each backend does to hold it, which reward hacks
it blocks, and how a slow or broken solution is scored. For the helpers themselves see
[write a verifier](verifiers.md); for provider setup see [sandboxes](../sandboxes.md).

## Two processes, one protocol

The judge materializes the verifier and the solution in separate directories of the run and
starts the solution as a separate process through `deepgym_solution`. `load_solution` returns
a proxy, and every call on it goes over a pipe as JSON: the call name and its arguments go
out, and plain data comes back, with a handle for any value that isn't plain data. The
judge's own stdout carries the protocol verdict; the solution's stdout never reaches it.

```mermaid
flowchart LR
  subgraph judge["Judge process"]
    verifier["verifier.py"] --> proxy["deepgym_solution proxy"]
  end
  subgraph solution["Solution process"]
    code["solution.py"]
  end
  proxy -- "call: name + plain data" --> code
  code -- "result: plain data or handle" --> proxy
  code -. "cannot read" .-> files[("judge files<br/>test_cases.json")]
  code -. "cannot write" .-> verdict["judge stdout<br/>(the verdict)"]
```

## What crosses the boundary

- **Plain data only**: `None`, `bool`, `int`, `float`, `complex`, `str`, `bytes`, `list`,
  `tuple`, `set`, `frozenset` and `dict`, and from Python's own modules `Decimal`, `Fraction`,
  `UUID`, `date`, `time`, `datetime` and `timedelta`.
- **Anything else is a handle**: any other object the solution returns reaches the judge as an
  opaque handle, not as the object, so the judge's comparison never runs the solution's code. So
  does an object of a subclass of the last seven, such as `pandas.Timestamp`, a time in a zone
  that is neither a `timezone` nor a `ZoneInfo`, and a `Decimal` or `Fraction` with more than
  131,072 digits. The judge can call the object's methods through the handle. It can't read an
  attribute: `account.balance == 5` is false there, whatever the balance is. So let the task ask
  for a method, or for a function that returns plain data, or read it in
  [lines of your own beside the answer](verifiers.md#asking-for-more-than-plain-data). An
  attribute that the judge sets there, as in `node.left = 1`, stays on the judge's side. The
  object never gets it, and `RunResult.stderr` says so once for each name.
- **The judge's files stay behind**: a solution reads its own directory and the runtime next
  to it, plus the directories a `run_solution` call is given as `cwd`, not the judge's files
  and not the folder of its own environment.
- **deepgym stays hidden**: locally, no deepgym package on the solution's import path can be
  imported, so imported helpers can't reach the judge's code.
- **Time counts as the solution's** once the verifier reads the solution or starts it
  (`solution_source`, `load_solution`, `load_files`, `run_solution`): a case that hangs in
  the solution is a solution timeout, not a verifier bug.

## What each backend does

| Backend | The solution gets |
|---|---|
| Daytona, Modal, E2B, Docker, Apple container | A separate unprivileged user, never the judge's, with every capability dropped and `no-new-privs`. No network: the provider blocks it, or the solution gets its own network namespace with loopback only, and a sandbox that can do neither is refused. It can't read the judge's files. |
| `local` on macOS | `sandbox-exec`: no network, read access to this run's own directories and to what programs need of the operating system, of Homebrew and MacPorts and of the Python installation only, and no forking. |
| `local` on Linux | `bwrap`: the same read set bound read-only into a fresh root, `--unshare-all`, so no network and no access to the host's processes or sockets, and no capabilities, also if DeepGym runs as root. On x86-64 and ARM64 the solution can't make namespaces of its own, as in Docker. So a program that starts a sandbox by itself, such as Chromium, needs `--no-sandbox`. Under `deepgym qa --mutants` so does one that the verifier starts. |
| `local` with no sandbox | Refused with `SandboxError` unless `DEEPGYM_ALLOW_UNSANDBOXED=1` is set; the solution can then read every file you can, and the run records that. |

With a sandbox provider the solution runs as the solver user, never as root and never as the
judge's uid, and the ids are checked before anything starts. Files the verifier shares are
handed over without following symlinks, so a link can't lead into a judge-owned file.

`bwrap` builds a fresh root: only the read trees are bound (read-only), `/proc` and `/dev`
are new, and the solution's own scratch directory (or the `cwd` the verifier passes) is the
only writable path. `sandbox-exec` denies reads of `/` and then allows the same set, denies
writes outside the run's directories, denies `mach-lookup`, AppleEvents and signals to
processes outside the sandbox, and denies `process-fork`, so the solution can't start other
processes. On macOS the solution still runs as your user, so keep local macOS runs for code
you trust and use a sandbox provider or Linux for untrusted code. A local macOS run warns
once when the environment you start DeepGym with holds secret-looking names. The solution
can't read the `env_vars` that an environment gives its verifier, except on macOS a few that
Python or the system needs as a process starts: `PATH`, `TZ` and names that begin with `PYTHON`,
for example. One with `KEY`, `TOKEN`, `SECRET`, `PASSWORD` or `CREDENTIAL` in its name is never
among them, so give a secret such a name. Programs that the verifier starts get all `env_vars`
too, as do the processes of `multiprocessing`, and on macOS a solution that runs
at the same time, in this run or another, can read them there. If yours starts any, take each key
out first: `key = os.environ.pop('API_KEY', None)`. Keep the `None`, since the processes of
`multiprocessing` run the top of `verifier.py` again, without the key.

In local mode on Linux, an answer can't use the kernel's keyring or read its log any more, as in
Docker. This holds on x86-64 and ARM64.

Both local backends start the solution with an empty environment (`env -i`) and `HOME` and
`TMPDIR` set to its own scratch directory (or the `cwd` the verifier passes), so the judge's
variables aren't in it.

Locally, each run gets its own directory under a hidden runs root, removed when the run ends.
Sibling runs in a batch can't read each other's verifiers, solutions or scratch. On macOS the
user's home, other runs' temporary files, mounted volumes and daemon sockets are unreadable.
Each local `RunResult` records which sandbox ran its solution in `isolation` (`macos`,
`bwrap` or `none`).

There is one deliberate exception. A verifier that might run code in-process, as under
mutation testing, can be confined with the whole run inside a single sandbox:
`DeepGym(mode='local', confine_local_judge=True)`, which `deepgym qa --mutants` uses. The host
is then protected from everything in the run, but the solution inside it can still read the
judge's files, so this mode is for code that isn't adversarial.

## Which reward hacks this blocks

- **A fake score line**: the solution's stdout is not the verdict channel, and only the
  judge's verdict counts. A verifier that runs the solution without `load_solution` or
  `run_solution` has to [see to that itself](verifiers.md#output-protocol).
- **Patching the verifier**: the solution never imports or edits the judge's module; the
  process is separate and its files are unreadable.
- **An object that equals everything**: comparison happens in the judge, on plain data, so a
  solution's `__eq__` can't make a failed case pass.
- **Reading the expected answers**: test cases live in the judge's directory, and only the
  directories the verifier shares are readable.
- **Breaking the verifier to dodge the score**: whatever a call does (raise, exit, hang,
  return garbage) reaches the verifier as a `SolutionError` and scores 0. A verifier that
  can't judge raises instead, so the run has no verdict rather than a free pass.

## Timeouts and partial credit

- `case_timeout` (default 10 s) bounds each call; a `with case_timeout(seconds):` block
  gives its calls a longer limit.
- The run's `timeout` (default 30 s) and the solution-load limit (30 s) bound the whole
  thing. None of them counts [the time in which other programs had every
  CPU](verifiers.md#time-limits). A case that runs out raises a `SolutionError`: also a `TimeoutError` from a
  `load_solution` call, and a `subprocess.TimeoutExpired` from `run_solution`.
- Catch `SolutionError` per case to keep partial credit: the other cases still score.
  Uncaught, it ends the run as a judged 0 with `error_type` `solution_timeout`.
- A verifier error (exit 2) before the solution's output is in play ends the run with no
  verdict; the same failure after that point is a judged 0, so a solution can't turn its own
  crash into a masked run.

## Where this is tested

`tests/test_isolation.py` covers the claims above: the reward-hack cases, that a local
sandbox reads nothing a user or another process wrote, that every deepgym copy on the path
stays hidden, that a run with no sandbox refuses unless allowed, the timeout and
`SolutionError` classification, and the sandbox rule that refuses to run the solution as
root. `tests/test_sandboxes.py` covers the refusal to run it as the judge.
