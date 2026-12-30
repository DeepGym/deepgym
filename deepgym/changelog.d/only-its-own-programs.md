### Fixed

- **After a run in local mode, DeepGym could, very rarely, end another program of yours.** It ended what the verifier had left running by its number, and once that is gone, the system may give the number to another program. DeepGym now checks first whose number it is. The same holds for a session's command that reaches its limit.
