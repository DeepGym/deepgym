### Fixed

- A long CLI agent run no longer ends with no verdict when the sandbox provider loses one of the thousands of polls the host sends it in an hour. Each poll does the same when it runs twice, so one the provider loses in transport is sent again for up to 60 seconds, with the host relay or without it, as the relay's own calls already were. If the provider loses it for all that time, the run ends with no verdict, as before, with an error that names the 60 seconds. The cleanup of a run that did not finish, one stopped with Ctrl-C say, still sends each call once.
- A host relay run whose poll the sandbox provider lost after its deadline or a budget stopped it could end as the policy's failure: sending the poll again used up the 20 seconds the supervisor has to stop the CLI. Such a poll is now sent once, and a lost one ends the run with no verdict.
- A call the host sends again logs one warning, and its later resends log at debug level, instead of one warning each.
- A CLI run that an error ended, and whose cleanup then failed, keeps that error's text, with the cleanup steps that failed on a second line. Its error named only the cleanup before.
- When a failed step ends an episode, the trace's `error` (the `end` event's) now holds that step's error, with the sandbox provider's own text, instead of null.
