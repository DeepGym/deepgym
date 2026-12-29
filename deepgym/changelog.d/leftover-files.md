### Fixed

- **In SWE-bench Pro and in image-based repo tasks, such as MiMo's, a right patch scored 0 if it also named a binary file,** such as a `.db`, `.png` or `.pyc` that a test run had left behind. That was so in every version until now. For such a file `git diff` writes only `Binary files ... differ`, and `git apply` then refused the whole patch. DeepGym now leaves these files out, and the `output` names them. Compiled files are always left out: Python's everywhere, others, such as `.o` and `.jar`, in test folders. You find the old results by `without full index line` in the `output`. Grade their answers again.

### Changed

- **SWE-bench Pro takes no binary file from a patch any more, as in the benchmark's own evaluation.** Until now DeepGym applied one that `git diff --binary` had written. In other repo tasks it still does. If you compare scores with the benchmark's, grade the answers again that hold `GIT binary patch`.
