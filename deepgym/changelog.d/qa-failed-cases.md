### Added

- `deepgym qa` lists every case that the reference, the unfixed code of a patch and each control failed, with the reason, in a file beside its report, and prints the path. An answer that failed before any case ran, such as a diff that does not apply, is listed with what the verifier said. The agent of a build gets the same file in its workspace. The report itself says only what each of them scored.
