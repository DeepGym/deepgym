### Fixed

- If the verifier of your multi-turn gym runs the agent's code, each check in local mode left folders in `/tmp`, wherever `TMPDIR` points. Now it deletes them at its end. This shows the old ones: `find /tmp/ -maxdepth 1 -name 'deepgym_run_*'`. With `-exec rm -rf {} +` behind it, it deletes them. Do that while no run is going on.
