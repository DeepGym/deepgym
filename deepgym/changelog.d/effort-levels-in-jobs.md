### Fixed

- **Jobs in the UI now work with OpenAI models that lack the effort level `max`.** Each request asked for `max`, so a model with lower levels only, or with none, such as `gpt-4.1-mini`, refused them all, and the job had no result. A job on OpenAI's API now asks for the highest level that its model takes, and asks a model that has none without one, as `deepgym screen` does without `--effort`. A model that takes `ultra` is asked at `ultra`. Jobs and screens now also find the level behind an older LiteLLM, which fails with a 500 on one that it doesn't know.
