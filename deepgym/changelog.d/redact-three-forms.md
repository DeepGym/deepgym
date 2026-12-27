### Fixed

- Redaction finds a password in structured data by the name it stands under: in an observation's `metadata={"password": "..."}`, a verifier's `metrics` or sampling settings. Before, it was only found in text. The name has to say that it is for a secret, as `client_secret` and `API_KEY` do and `sort_key` does not.
- It knows the tokens of 42 more services by their form, such as `pypi-...`, `sk_test_...`, `SG....` and `hvs....`, also where no name stands beside them.
- It finds app passwords in groups (`"abcd efgh ijkl mnop"`) and most quoted values with blanks in a line such as `DB_PASSWORD="..."`. In JSON and YAML most quoted values with blanks stay readable, since they look like labels. `docs/traces.md` lists what is found and what stays readable.
