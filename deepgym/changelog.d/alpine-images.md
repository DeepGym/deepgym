### Fixed

- Images made from Alpine work in Docker mode if they have the [packages that a sandbox needs](docs/sandboxes.md#per-environment-images). DeepGym took a warning that `useradd` prints there for the ids of the users, so a run ended with "Refusing to run the solution as root or an unknown id: or:non-executable", and a Harbor task with "not enough values to unpack".
- An image without GNU coreutils, or without python3, is told so in one sentence. Before, the error held the help text of BusyBox, or named the wrong thing.
