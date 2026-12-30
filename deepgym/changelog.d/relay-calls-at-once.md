### Fixed

- **On the host relay, model calls that one Claude Code or Codex run makes at the same moment no longer break each other's connection.** An agent and its helpers make such calls. In rare cases one of them could not connect: the log had the warning `The relay got no answer from the model API: ConnectError: [SSL: TLSV1_ALERT_DECODE_ERROR]`, and the CLI got a `502` and made the call again within a second. No score was affected, so there is nothing to run again.
