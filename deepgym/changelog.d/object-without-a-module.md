### Fixed

- **An answer got a 0 if it returned an object of a class without a `__module__`**, as `type()` makes one in an `exec`. The `output` ended with `AttributeError: __module__`. The verifier can call its methods now, as with any other object. Grade these answers again, and export your Harbor tasks again.
