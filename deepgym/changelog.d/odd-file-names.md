### Fixed

- **In SWE-bench Pro and in image-based repo tasks, a wrong patch got no verdict if it named a file whose name isn't UTF-8,** such as `"a/caf\351.txt"`, as git writes it. That was so in every version until now: if such a patch didn't apply, the run ended with `verifier_error`. It now scores 0 with `patch_apply_failed`, like any other patch that doesn't apply. You find these runs by `UnicodeDecodeError` in the `output`. Grade their answers again.
