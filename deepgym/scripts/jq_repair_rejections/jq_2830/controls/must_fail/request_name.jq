.collection | recurse(.item[]?) | select(.request and (.name | test("Initialization|Callback"))) | {name, flag: .protocolProfileBehavior}
