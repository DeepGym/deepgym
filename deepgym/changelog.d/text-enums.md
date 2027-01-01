### Fixed

- **A right answer that returns a member of a text enum got a 0.** For the answer below, `sol.check(1) == "ok"` was false: the verifier got the member's name, `Status.OK`, and not its value. Now it gets the value, and so does an answer that a verifier gives such a member to. If you wrote a verifier for the name, let it expect the value.

  ```python
  class Status(str, Enum):
      OK = "ok"
  def check(n): return Status.OK
  ```
- **A right answer that returns a text which Django marks as safe got a 0.** `format_html()`, `mark_safe()` and every rendered template give such a text. The verifier got an object in place of it.
