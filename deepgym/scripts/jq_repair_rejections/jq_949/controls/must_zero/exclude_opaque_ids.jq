.Statement |= map(select(.Principal.AWS | startswith("AROA") | not))
