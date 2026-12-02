.Statement |= map(select(.Principal.AWS | test(":root$|:user/")))
