### Changed

- QA checks that a verifier runs a Python answer, and that a diff that changes nothing
  earns nothing. `reference_execution` now also covers a Python reference that defines a
  function or a class: a verifier that reads the answer with `solution_source` and
  grades its text fails. The check is skipped, not failed, when the verifier ran only
  code QA cannot match to the answer, such as a script of its own that imports it. It
  is inconclusive when the verifier ran the reference's contents also for the empty and
  stub answers, as a copy of the reference shipped as a support file does, and it does
  not run for an environment whose `language` is not `python`.
  `unchanged_fails` grades two diffs for a `reference_solution.diff`: a hunk of zero
  lines, and one line added to the end of a file the reference changes (a comment
  where QA knows the language's comment syntax, a blank line elsewhere). A verifier
  that pays the unfixed code for the cases it already passed fails, also when it pays
  nothing for a patch that changes no bytes. `deepgym check` runs both. Existing QA
  approvals need a fresh run under the updated rules.
