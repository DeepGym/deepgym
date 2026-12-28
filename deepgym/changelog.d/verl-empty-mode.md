### Fixed

- **With an empty `mode:` in the config of verl's session tool, the model's commands could run on the training machine.** The tool's default is `daytona`, but it was used only if `mode` was missing. An empty `mode:` was taken for `auto`, which is local mode if `DAYTONA_API_KEY` isn't set or `deepgym[daytona]` isn't installed. Only the log told of it, and not in every version. Now an empty `mode:` is `daytona` too.

  **If your tool config has an empty `mode:`, look in the logs of your training runs** for one of these lines:
  - `A local session runs agent actions on this machine with no sandbox` (since 0.6.2)
  - `Daytona init failed, falling back to local mode`

  If one is there, the commands that the model wrote ran on that machine, without a sandbox and with the rights of the training process. Before 0.6.2, a run without `DAYTONA_API_KEY` did the same and logged nothing.

  Without a Daytona key or `deepgym[daytona]`, such a training run now stops with an error. To train without Daytona, name another mode: a sandbox such as `e2b`, or `local` if the model's commands may run on that machine.
