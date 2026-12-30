### Fixed

- **An API agent's run goes on when the model's reply holds half a character,** such as half an emoji (`\ud83d` in JSON), or an emoji that the stream cut in two. Until now, also in 0.8.28, the run ended there with `error` and was graded as it was then. `�` (U+FFFD) now takes the place of the half, and the cut emoji is whole again. This concerns `AnthropicToolAgent`, `OpenAIToolAgent` and the two agents for a desktop, `AnthropicComputerAgent` and `OpenAIComputerAgent`.
  - A run has no verdict (`provider_error`) if Claude's stream breaks off inside an emoji, or cuts one in the input of a tool call, which Anthropic's SDK can't read. Until now it was graded.
  - A run still ends with `error`, and is graded, if Claude itself writes half a character into the input of a tool call.
  - You find the old runs by `UnicodeEncodeError` in the `error` of their `AgentResult`. `deepgym screen` counted them as misses with the reason `error`. Run them again.
