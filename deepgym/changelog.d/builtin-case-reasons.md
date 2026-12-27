### Fixed

- `deepgym check` no longer refuses any gym that `deepgym list --examples` names. It refused `api_request`, `cve_2021_44228_log_triage` and `web_path_traversal_toy`, because their failed cases did not say why. Each of their cases now says what was asked for and what the gym found in the answer. On a desktop it refused the five desktop gyms too. A case of theirs, and of an OSWorld task when you import it again, now says whether what it is named after holds. No score changed.
- `deepgym check` also passes for `two_sum`, `python_sorting` and `string_manipulation`, which load by name and had no `metadata.json`.
- The browser gyms `signup_form`, `todo_list`, `settings_tabs` and `expense_sheet` start on E2B again. E2B's desktop has Chrome 159 now. Its debug port lists no page where a policy turns developer tools off, as DeepGym's does, and the setup waited there until it gave up with "app did not load".
