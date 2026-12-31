### Changed

- **If a verifier goes through a list of the functions it calls, the prompt of `deepgym screen` now names them: the last code block that defines them is graded.** The MBPP tasks from `scripts/import_mbpp.py` have such a verifier. Until now it said only that the last block counts. Pass rates at such tasks from before and after aren't measured with the same prompt.

### Fixed

- **A right answer is found in three more kinds of replies.** They scored 0, or less than they earned.
  - **The model breaks off in the middle of its code and starts again without closing the block.** The second block is graded now if it defines what the verifier calls. That goes for the reward functions, the trainer integrations, `extract_code()`, the lm-eval tasks, `deepgym screen` and `deepgym qa --model`. If the first version was right and the second is wrong, such a reply now scores less, as it does with two closed blocks.
  - **The verifier goes through a list of the functions it calls,** as in the MBPP tasks from `scripts/import_mbpp.py`. `extract_code()` didn't see their names and took the last code block, such as one with tests. You needn't import the tasks again.
  - **A patch stands in a block of four or more backticks, and its own last line has three.** It was cut off there, in `dg.run` for repo tasks, SWE-bench Pro and CyberGym as well.

  [Which code runs](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/training/reward-contract.md#which-code-runs).
