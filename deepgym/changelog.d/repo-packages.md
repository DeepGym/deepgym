### Changed

- The docs say how to give a build the packages that your code imports: beside DeepGym with `--mode local`, or in an image for Docker. Without them the build ended with "ModuleNotFoundError", and nothing had said so before. Install the packages alone, not your project: its installed copy has the fix, so the gym would not test the repair.
- If such a package is missing, the guide tells the agent of a build to stop and to name it, and never to write a stand-in for it. The guide had no word on packages.
