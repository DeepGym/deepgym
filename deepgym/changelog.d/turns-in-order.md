### Fixed

- Do several threads of your verifier call one module? They now take turns in the order in which they called. Before, a thread that had just had its turn often got the next one too, so another waited much longer than its share.
- If your verifier also gives up on a thread after some time, as with `future.result(timeout=3)`, a right answer could lose a case by that. Then grade again each answer that lost points. If you have exported such a gym to Harbor, export it again.
