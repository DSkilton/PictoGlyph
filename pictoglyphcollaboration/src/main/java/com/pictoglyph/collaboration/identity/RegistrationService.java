package com.pictoglyph.collaboration.identity;

import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.security.crypto.password.PasswordEncoder;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.List;
import java.util.Optional;

@Service
public class RegistrationService {
    private static final String VERIFY_EMAIL = "VERIFY_EMAIL";
    private static final String RESET_PASSWORD = "RESET_PASSWORD";
    private final JdbcTemplate jdbc;
    private final PasswordEncoder passwords;

    public RegistrationService(JdbcTemplate jdbc, PasswordEncoder passwords) {
        this.jdbc = jdbc;
        this.passwords = passwords;
    }

    @Transactional
    public Optional<Delivery> register(String emailInput, String displayName, String password) {
        AcademicEmail email = AcademicEmail.parse(emailInput);
        return createPending(email, displayName, password).flatMap(id -> issue(id, email.address(), VERIFY_EMAIL));
    }

    @Transactional
    public boolean registerInvited(String emailInput, String displayName, String password, String code) {
        AcademicEmail email = AcademicEmail.parse(emailInput);
        String digest = VerificationToken.digest(code);
        int consumed = jdbc.update("""
                UPDATE collaboration.account_invitation SET consumed_at=now()
                WHERE digest=? AND email=? AND consumed_at IS NULL AND expires_at>now()
                """, digest, email.address());
        if (consumed != 1) return false;
        long id = createPending(email, displayName, password).orElseThrow(() -> new IllegalArgumentException("Account unavailable"));
        jdbc.update("UPDATE collaboration.user_account SET status='PENDING_APPROVAL',email_verified_at=now() WHERE id=?", id);
        audit(id, "INVITATION_VERIFIED");
        return true;
    }

    private Optional<Long> createPending(AcademicEmail email, String displayName, String password) {
        PasswordPolicy.validate(password);
        if (displayName == null || displayName.isBlank() || displayName.length() > 200) throw new IllegalArgumentException("Invalid name");
        List<Long> ids = jdbc.queryForList("""
                INSERT INTO collaboration.user_account(email,email_domain,institution_id,password_hash)
                SELECT ?,d.domain,d.institution_id,? FROM collaboration.institution_domain d
                JOIN collaboration.institution i ON i.id=d.institution_id
                WHERE d.domain=? AND d.approved AND i.active
                ON CONFLICT (email) DO NOTHING RETURNING id
                """, Long.class, email.address(), passwords.encode(password), email.domain());
        if (ids.isEmpty()) return Optional.empty();
        long id = ids.getFirst();
        jdbc.update("INSERT INTO collaboration.researcher_profile(account_id,display_name) VALUES (?,?)", id, displayName.strip());
        jdbc.update("INSERT INTO collaboration.user_role(account_id,role) VALUES (?,'RESEARCHER')", id);
        audit(id, "ACCOUNT_REGISTERED");
        return Optional.of(id);
    }

    @Transactional
    public Optional<Delivery> resend(String emailInput) {
        return issueForExisting(emailInput, VERIFY_EMAIL, "PENDING_EMAIL");
    }

    @Transactional
    public Optional<Delivery> requestReset(String emailInput) {
        return issueForExisting(emailInput, RESET_PASSWORD, "ACTIVE");
    }

    private Optional<Delivery> issueForExisting(String emailInput, String purpose, String state) {
        AcademicEmail email = AcademicEmail.parse(emailInput);
        var ids = jdbc.queryForList("""
                SELECT a.id FROM collaboration.user_account a
                JOIN collaboration.institution_domain d ON d.domain=a.email_domain AND d.institution_id=a.institution_id
                JOIN collaboration.institution i ON i.id=a.institution_id
                WHERE a.email=? AND a.status=? AND d.approved AND i.active FOR UPDATE OF a
                """, Long.class, email.address(), state);
        if (ids.isEmpty()) return Optional.empty();
        return issue(ids.getFirst(), email.address(), purpose);
    }

    private Optional<Delivery> issue(long id, String address, String purpose) {
        boolean recent = Boolean.TRUE.equals(jdbc.queryForObject("""
                SELECT EXISTS(SELECT 1 FROM collaboration.account_token WHERE account_id=? AND purpose=? AND created_at > now()-interval '60 seconds')
                """, Boolean.class, id, purpose));
        if (recent) return Optional.empty();
        jdbc.update("UPDATE collaboration.account_token SET consumed_at=now() WHERE account_id=? AND purpose=? AND consumed_at IS NULL", id, purpose);
        String token = VerificationToken.generate();
        jdbc.update("INSERT INTO collaboration.account_token(digest,account_id,purpose,expires_at) VALUES (?,?,?,now()+interval '30 minutes')", VerificationToken.digest(token), id, purpose);
        return Optional.of(new Delivery(address, purpose, token));
    }

    @Transactional
    public boolean verify(String token) {
        Optional<Long> id = consume(token, VERIFY_EMAIL, "PENDING_EMAIL");
        if (id.isEmpty()) return false;
        jdbc.update("UPDATE collaboration.user_account SET status='PENDING_APPROVAL',email_verified_at=now() WHERE id=?", id.get());
        audit(id.get(), "EMAIL_VERIFIED");
        return true;
    }

    @Transactional
    public boolean reset(String token, String password) {
        PasswordPolicy.validate(password);
        Optional<Long> id = consume(token, RESET_PASSWORD, "ACTIVE");
        if (id.isEmpty()) return false;
        jdbc.update("UPDATE collaboration.user_account SET password_hash=?,auth_version=auth_version+1 WHERE id=?", passwords.encode(password), id.get());
        jdbc.update("UPDATE collaboration.account_token SET consumed_at=now() WHERE account_id=? AND consumed_at IS NULL", id.get());
        audit(id.get(), "PASSWORD_RESET");
        return true;
    }

    private Optional<Long> consume(String token, String purpose, String state) {
        String digest = VerificationToken.digest(token);
        var ids = jdbc.queryForList("SELECT account_id FROM collaboration.account_token WHERE digest=? AND purpose=?", Long.class, digest, purpose);
        if (ids.isEmpty()) return Optional.empty();
        long id = ids.getFirst();
        var active = jdbc.queryForList("""
                SELECT a.id FROM collaboration.user_account a
                JOIN collaboration.institution_domain d ON d.domain=a.email_domain AND d.institution_id=a.institution_id
                JOIN collaboration.institution i ON i.id=a.institution_id
                WHERE a.id=? AND a.status=? AND d.approved AND i.active FOR UPDATE OF a
                """, Long.class, id, state);
        if (active.isEmpty()) return Optional.empty();
        int consumed = jdbc.update("UPDATE collaboration.account_token SET consumed_at=now() WHERE digest=? AND purpose=? AND consumed_at IS NULL AND expires_at>now()", digest, purpose);
        return consumed == 1 ? Optional.of(id) : Optional.empty();
    }

    private void audit(long id, String event) {
        jdbc.update("INSERT INTO collaboration.audit_event(actor_id,event_type,subject_type,subject_id) VALUES (?,?,'ACCOUNT',?)", id, event, id);
    }

    public record Delivery(String address, String purpose, String token) {
        @Override public String toString() { return "Delivery[redacted]"; }
    }
}
