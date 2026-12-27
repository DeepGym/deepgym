### Fixed

- In local mode an answer never sees the files of its own environment. Did you run environments in local mode from a folder below `/usr` or `/etc`, for example from `/usr/src/app` in a container, from Homebrew's or MacPorts' folder, or from inside the folder of a Python such as `~/miniconda3`? Then run them again with this version.
- Do you give a verifier keys or passwords through `env_vars`, and did you run answers that you do not trust in local mode on Linux? Then replace those keys, and run such answers again with this version.
- On Linux an answer in local mode holds no capabilities any more, also if DeepGym runs as root. Did you run the environments that come with DeepGym in local mode as root, for example in a container? Then run them again with this version.
- On macOS local mode works if DeepGym's Python lies in a folder whose name has a letter outside ASCII, such as `~/Projekte/Prüfung`. Before, every answer ended with "could not start the solution".
- In local mode an answer no longer sees a program that has a folder of its own below `/usr/local`, such as `/usr/local/go`. Install it with your system's packages, or run the environment with `--mode docker` in an image that has it.
