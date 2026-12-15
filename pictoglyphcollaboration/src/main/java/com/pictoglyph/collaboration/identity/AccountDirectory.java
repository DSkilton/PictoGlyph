package com.pictoglyph.collaboration.identity;

import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.security.core.authority.SimpleGrantedAuthority;
import org.springframework.security.core.userdetails.UserDetailsService;
import org.springframework.security.core.userdetails.UsernameNotFoundException;
import org.springframework.stereotype.Service;

import java.util.List;
import java.util.Optional;

@Service
public class AccountDirectory implements UserDetailsService {
    private static final String ACCOUNT = """
            SELECT a.id,a.email,a.password_hash,a.auth_version,
                   (a.status='ACTIVE' AND a.email_verified_at IS NOT NULL AND a.approved_at IS NOT NULL AND d.approved AND i.active) AS enabled
            FROM collaboration.user_account a
            JOIN collaboration.institution_domain d ON d.domain=a.email_domain AND d.institution_id=a.institution_id
            JOIN collaboration.institution i ON i.id=a.institution_id
            """;

    private final JdbcTemplate jdbc;

    public AccountDirectory(JdbcTemplate jdbc) {
        this.jdbc = jdbc;
    }

    @Override
    public CollaborationPrincipal loadUserByUsername(String username) {
        try {
            return find(ACCOUNT + " WHERE a.email=?", AcademicEmail.parse(username).address()).orElseThrow(() -> new UsernameNotFoundException("Invalid credentials"));
        } catch (IllegalArgumentException e) {
            throw new UsernameNotFoundException("Invalid credentials");
        }
    }

    public Optional<CollaborationPrincipal> current(long accountId) {
        return find(ACCOUNT + " WHERE a.id=?", accountId);
    }

    private Optional<CollaborationPrincipal> find(String sql, Object argument) {
        var rows = jdbc.query(sql, (rs, n) -> new Account(rs.getLong("id"), rs.getLong("auth_version"), rs.getString("email"), rs.getString("password_hash"), rs.getBoolean("enabled")), argument);
        if (rows.isEmpty()) return Optional.empty();
        Account account = rows.getFirst();
        List<SimpleGrantedAuthority> roles = jdbc.query("SELECT role FROM collaboration.user_role WHERE account_id=? ORDER BY role", (rs, n) -> new SimpleGrantedAuthority("ROLE_" + rs.getString(1)), account.id());
        return Optional.of(new CollaborationPrincipal(account.id(), account.authVersion(), account.email(), account.passwordHash(), account.enabled() && !roles.isEmpty(), roles));
    }

    public Optional<Profile> profile(long id) {
        return jdbc.query("""
                SELECT a.id,a.email,p.display_name,i.name AS institution,p.orcid,p.biography
                FROM collaboration.user_account a JOIN collaboration.institution i ON i.id=a.institution_id
                JOIN collaboration.researcher_profile p ON p.account_id=a.id WHERE a.id=?
                """, (rs, n) -> new Profile(rs.getLong("id"), rs.getString("email"), rs.getString("display_name"), rs.getString("institution"), rs.getString("orcid"), rs.getString("biography")), id).stream().findFirst();
    }

    private record Account(long id, long authVersion, String email, String passwordHash, boolean enabled) {}
    public record Profile(long id, String email, String displayName, String institution, String orcid, String biography) {}
}
