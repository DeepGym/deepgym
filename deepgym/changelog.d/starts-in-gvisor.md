### Fixed

- **Do you grade in local mode inside gVisor, for example in a Modal container, with several answers at once?** Some right answers scored 0, lost a part of their cases or got no verdict, as two that start at the same moment get in each other's way there. This is over. If you kept the results, look for `could not start the solution again` in the `output` of each run and in the errors of its cases, and grade those answers again.
