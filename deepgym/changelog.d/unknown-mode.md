### Fixed

- **`DeepGym(mode='Docker')` ran in local mode, and nothing said that `Docker` is no mode.** The same happened with any other such word, also in `AsyncDeepGym` and in a trainer's config, such as `reward_kwargs: {mode: Docker}` for verl. If `DAYTONA_API_KEY` was set, such runs went to Daytona. Now DeepGym stops with a `ValueError` that names the modes: `local`, `daytona`, `auto`, `apple`, `docker`, `modal` and `e2b`. For both clients an empty mode is still `auto`.

  **Look at the `mode` in your code and in your configs.** If one was wrong and the gym names an image, right answers can have scored 0, in a training run too, because local mode doesn't use the image. Grade those answers again. To see where a saved result ran, look at its `sandbox_id`: it is `local` in local mode, or `local-session` for an agent's session.

  With verl, [try the mode before you start](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/training/verl.md#reward-function), since its v1 trainer only logs such an error. The command line and the DeepGym UI take only the modes, so nothing changes there.
