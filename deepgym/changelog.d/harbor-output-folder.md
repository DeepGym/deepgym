### Changed

- A Harbor run says in `RunResult.stderr` what the agent left of each output, before the output of the tests: `Left by the agent: '/app/out': 3 files, 1840 bytes`, or that it was not there. Before, it named only a link that it left out.
- A file that the agent can't read, a socket or a device in a declared folder is not handed over, and `stderr` says so. Before, the run was graded 0.

### Fixed

- The tests of a Harbor task get what the agent left in Harbor's own folder for outputs, `/logs/artifacts`, whether the task declares it or not. An agent that is not root can write to it now. A task that declares it under `artifacts` can be imported, which was refused ("overlaps /logs"). On E2B, a grader that goes on with the agent's machine checks the links in this folder as it checks those in the work directory. They may lead into the work directory too.
  - **Run again** what scored 0 in a Harbor task whose instructions or tests name `/logs/artifacts`. With most settings and sandboxes the answer never reached the tests, and nothing said so.
