### Fixed

- Does your verifier fork processes, as `multiprocessing` does on Linux before Python 3.14, while threads of it run the answer? A process that then ran the answer too could hang. And a run of the answer in a thread could wait until such a process had ended. The case counted as wrong, or the whole run was out of time, locally and in every other sandbox. Neither happens any more.
- If yours does, grade again each answer that lost points. No text in the traces shows all of them. If you have exported such a gym to Harbor, export it again.
