### Fixed

- Runs in which the agent works with several helpers at once no longer lose requests to the model API. When one answer was written to the sandbox, the host relay closed its connection, which another request could be using by then. That request came back to the CLI as a 502 and was sent again, and a run that lost eleven in a row ended with no verdict. Each request now has a connection of its own.
