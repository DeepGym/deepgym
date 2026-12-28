### Fixed

- Does your verifier call one module from several threads at once, with a `ThreadPoolExecutor` for example? Then one thread could take the reply that another waited for. That call ended with `solution call exceeded`, and others with `the solution process exited during the call`. So right answers lost cases or ran out of time. With 0.8.23, each of our trials with two threads lost some: 3 to 14 of 24 calls that took 30 milliseconds each. With 0.8.22 it was one trial in five with two threads, and every one with eight.
- Now each thread waits for its turn, since a module works on one call at a time. The time limit of a call begins with its turn.
- If your verifier does that, grade again each answer that lost points. If you have exported a gym with such a verifier to Harbor, export it again.
