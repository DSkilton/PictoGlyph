package com.pictoglyph.collaboration.identity;

import org.springframework.security.core.GrantedAuthority;
import org.springframework.security.core.userdetails.User;

import java.util.Collection;

public final class CollaborationPrincipal extends User {
    private final long accountId;
    private final long authVersion;

    public CollaborationPrincipal(long accountId, long authVersion, String email, String passwordHash, boolean enabled, Collection<? extends GrantedAuthority> authorities) {
        super(email, passwordHash, enabled, true, true, true, authorities);
        this.accountId = accountId;
        this.authVersion = authVersion;
    }

    public long accountId() { return accountId; }
    public long authVersion() { return authVersion; }
}
