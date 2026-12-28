### Fixed

- In Docker and in every other sandbox, your verifier's worker processes could still end a script of another one: when it killed a worker, or when an alarm of its own went off, just as a script ended. A right answer could lose points that way. Local mode was right.
- A signal handler of your verifier that runs the answer no longer hangs or crashes it. In a sandbox the verifier could hang if a script was just starting or ending. In every mode it could crash with `TypeError: '>' not supported between instances of 'float' and 'NoneType'`.
- If your verifier does one of these, grade again each answer that lost points. If you have exported such a gym to Harbor, export it again.
