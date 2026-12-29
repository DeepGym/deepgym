### Fixed

- A verifier may set a `PATH` of its own before its imports too. Until now, each answer ended with `sandbox_error` and no verdict if folders of the system such as `/usr/bin` were missing in it.
