### Fixed

- Local runs with a big verifier start faster. With 0.8.24 each run read the verifier's code once more than with 0.8.23, so with verifiers of about 100 KB and 16 runs at once a batch took about a fifth longer.
