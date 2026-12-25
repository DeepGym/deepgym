### Changed

- When a run gets no verdict, `deepgym qa` and `deepgym check` ask the sandbox provider for a plain sandbox that runs a command. For a gym with an image of its own, Docker and Apple's `container` need only answer.
- If the provider works, a run lost on its way is made once more, but not one whose sandbox died or whose verifier broke or ran out of time. If not, nothing else is run, and `deepgym qa` names the gyms it left out.
- A run of `deepgym qa` that could not decide for want of a sandbox replaces no report in which a check passed or failed. That report stays, its new field `outage` tells when and why the last run could not finish, and the DeepGym UI says so beside the verdict. The exit code, `--json` and `--approve` go by the run itself.
- `deepgym build` ends as `gate_not_run` when the sandbox provider stops working under its gate before anything showed of the gym. With Daytona it ended as `gate_inconclusive`.
- The error of a provider names it, and for a refused key the variable that holds it: `E2B refused the key (E2B_API_KEY): ...`. Of a gateway in front of it, it names the status, not the page. A check that lost its sandbox gives the first line of the error as its reason.
- On Modal, DeepGym asks whether the sandbox still runs after a failed file write too, as after a failed command, and asks a second time a moment later. If the sandbox stopped, what ran in it may be why, so the run is a judged 0.

### Fixed

- `deepgym qa` says inconclusive, exit 2, for every kind of gym when E2B or Modal cannot be reached or refuses the key, as it did for Daytona, and so does `deepgym check` of a multi-turn gym. Both ended in `Error: ...` and exit 1, and `deepgym qa` saved no report and, with `--all`, judged none of the gyms after it. So did a Harbor task if E2B failed right after its reference passed.
- A run on Daytona ends when Daytona hangs. The search for what a failed start left behind had no time limit.
- A gateway that answers in place of E2B's API, a connection that Modal's client lost while the sandbox runs on, and a public image registry that does not answer Docker, `container` or DeepGym count as a failure of the infrastructure, in training too.
- The error of a container that does not start begins with the cause, not with what Docker prints while it pulls the image.
