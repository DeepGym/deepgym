### Changed

- The script on the empty Episodes page records a short log task: the agent reads `access.log`, writes the ids of the requests that failed with status 500 or above to `failed.txt`, and the grader passes only that list.
