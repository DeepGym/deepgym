### Fixed

- A verifier that calls the answer inside `map()`, `filter()` or a function of `itertools`, as in `all(map(check, cases))`, could pass an answer that failed, in every version so far. It no longer does. If your verifier does this, grade its answers again and export its Harbor tasks again.
