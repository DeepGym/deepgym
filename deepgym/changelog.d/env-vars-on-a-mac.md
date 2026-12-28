### Fixed

- In local mode on a Mac, what an environment gives its verifier through `env_vars` is the verifier's alone now, as on Linux since 0.8.23. A key in there is no longer a reason to use `--mode docker`, but answers that you do not trust [still are](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/verifier-isolation.md#what-each-backend-does). If your verifier starts programs or uses `multiprocessing`, take the key out first, with `key = os.environ.pop('API_KEY', None)`, since these get it too.
