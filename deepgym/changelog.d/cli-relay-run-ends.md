### Changed

- The `deepgym` command raises its own limit on open files, to 10,240 at most. A Mac's terminal starts it with 256, which the helpers of several attempts at once could use up.

### Fixed

- A host relay run that ends hangs up at once on every request the model API has not answered. It waited up to 30 seconds for them before, and one that was still connecting was sent after the run.
- A CLI that hangs up while it waits for an answer ends that request at the model API too, as the docs say. Before, only an answer that had begun was stopped.
- A SOCKS proxy that drops a connection to the model API while it is being made no longer ends the run as a failure of the sandbox. The CLI gets a 502, as with any other proxy.
- All the calls that an agent's helpers make in the same moment get through to the relay. Only five could wait in the sandbox before, and some of the others were reset or came late.
