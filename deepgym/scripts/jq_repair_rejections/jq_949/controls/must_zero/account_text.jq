.Statement |= map(select(.Principal.AWS | contains("AWS_ACCOUNT")))
