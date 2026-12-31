### Fixed

- **`deepgym screen` no longer calls a task `hard` if the model finished no answer to it.** It says `not measured` if each attempt reached the model's output limit, for example. Such a task may still be easy.
