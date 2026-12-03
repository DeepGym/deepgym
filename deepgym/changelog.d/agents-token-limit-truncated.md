### Fixed

- An agent episode that cannot go on because the provider ended a reply at a token limit
  is reported as cut short. The API tool and computer agents stop with the new
  `termination_reason` `token_limit`, and the session grades the state as it stood with
  `truncated` set, as it does for a spent budget. This covers an OpenAI response
  `incomplete` for `max_output_tokens` and an Anthropic reply stopped by `max_tokens`
  with a tool call unfinished, or by the model's context window. These used to end as
  `error`, graded without `truncated`, so a run cut at a limit read as a plain fail.
  The run is still scored: a policy that writes until the limit gets the score its work
  earned. Unchanged: a `Budget` with `stop_on_output_limit` set stops at any cut reply
  as `output_limit`, a single reply cut at the model's output limit fails as
  `output_limit`, and an Anthropic reply stopped by `max_tokens` with no tool call is
  asked to continue.
