### Fixed

- In Docker and in every other sandbox, the end of one script or module no longer ends the rest of an answer. Since 0.4.0, the module that your verifier had from `load_solution` or `load_files` ended with it, and so did each script that `run_solution` was running just then. A right answer could score 0 or lose points that way, if your verifier calls both for one answer, or one of them several times at once, in threads or worker processes. Local mode was right.
- If yours does either, grade again each answer that lost points. No text in the traces shows all of them. If you have exported such a gym to Harbor, export it again.
