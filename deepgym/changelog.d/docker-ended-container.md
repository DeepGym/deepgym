### Fixed

- **In Docker, the error names an image's `ENTRYPOINT` if the container stopped with it.** DeepGym starts that program with the arguments `sleep infinity`. When it ends, as in an image made for a single command, the container stops. The error gave no reason, as in `Could not hand over /app:`, or said `cannot exec in a stopped state`. Now it says that the container stopped, and names the line that turns the `ENTRYPOINT` off, `ENTRYPOINT []` in a Dockerfile.
