### Fixed

- A Claude Code or Codex run whose model call the provider failed gets no verdict, as
  the docs already said. Both CLIs report such a failure with its HTTP status (Claude
  Code in `api_error_status`, Codex only in the message of `turn.failed`), which the
  stream reader ignored: a refused key, a 429 or a 5xx ended as `error`, and the
  untouched workspace was scored as the model's work. A 401, 402, 403, 429 or 5xx now
  ends the run as `provider_error`, and any other status before the model's first output
  (the 400 for a bad header) as `setup_error`. A Codex transport failure with HTTP 408,
  which the reader counted as the provider's, is now read like any other status. The statuses are the ones
  an API agent's failed call gets no verdict for, now one rule for both
  (`deepgym.exceptions.is_provider_fault_status`), and an API agent's HTTP 402 (payment
  refused) now gets no verdict too, where it was scored. A Codex HTTP 400 whose body has
  the code `cyber_policy`, a request the provider's safety system blocked, ends the run as
  `provider_error` before the model's first output, with an error that starts with
  `Task triggers provider safety`, and as `safety_check`, scored, after it. Codex words an HTTP 500, a 503 for a
  model at capacity and a rate limit inside a stream without the number, and prints an
  HTTP 400 as the provider's error body alone: each is read as the status it came with. A
  model the provider does not know is still scored with Codex, which prints the provider's
  message with no status. A call the provider refused because the account is out of credit
  or over a spend limit also ends the run as `provider_error`, before and after the model's
  first output, so an account that runs dry does not score the episodes in flight as 0.
  Claude Code reports it as an HTTP 400 with the category `billing_error` or the provider's
  spend limit message, Codex as a sentence of its own with no status or as the provider's
  error body. Any other failure a CLI reports with no status is still scored.
