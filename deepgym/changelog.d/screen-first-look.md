### Fixed

- With `--effort`, `deepgym screen` starts after 10 seconds without a word from Anthropic on a model's levels. Behind an endpoint that never answers, it stood still.
- `deepgym screen` no longer says "Try --effort high." for a model whose highest level is `high` or lower, as it was asked at no higher one.
