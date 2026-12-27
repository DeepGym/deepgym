### Fixed

- If DeepGym itself ran on Python 3.11.0 to 3.11.7, an episode that had done its task could get a 0. `python3 --version` in its environment tells yours, and Debian 12's own is 3.11.2. It took several episodes at once in one process, and a step verifier or verl's tool. Python's parser can fail there while another thread uses it, and DeepGym took that for the agent's failure. It parses again now. This was rare: in a test at usual load none of 19,000 runs had it.
  - With a step verifier, such a 0 has `policy_sandbox_failure` as its `error_type` and "AST constructor recursion depth mismatch" in its `output`. Run those episodes again, as each one ended at that step.
  - verl's tool keeps neither, so nothing marks such a 0 there.
  - Other runs ended with that error or without a verdict.
