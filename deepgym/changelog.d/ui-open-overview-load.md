### Fixed

- An open Overview in the DeepGym UI no longer keeps the server busy when many gyms are registered. In 0.8.15 each refresh looked up the folder of every registered gym several times over, and compared every name your runs use with every gym. Now an answer looks up only what its names need. With well over a hundred registered gyms and nobody touching the page, the server used 0.6 seconds of CPU in 20 seconds instead of 4.3. A gym registered, removed or edited while the server runs still shows in the next refresh.
- The lists of gyms no longer fail on a gym's name too long for a folder, a folder called `registry.json`, a link into a folder you may not enter, or a registry entry without a path.
- A `registry.json` in the folder of a gym in the DeepGym folder is a file of that gym. Before, it was read as a registry, and one that is none failed the lists of gyms. A working registry kept deeper inside such a gym is no longer read.
- A gym's name is no longer read as a pattern when it holds `*`, `?` or `[`: a run of a gym named `*` was taken for the first gym of a benchmark in the DeepGym folder.
- A registry entry whose path starts with `/` is looked for at that path alone. Before, it was also looked for one level down in the DeepGym folder.
- On macOS with Python 3.12, a gym's folder or a `registry.json` whose name is in another letter case is now found, as with the other Python versions.
