package com.pictoglyph.collaboration.identity;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.mock.web.MockHttpSession;
import org.springframework.security.crypto.password.PasswordEncoder;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.test.web.servlet.MockMvc;
import org.testcontainers.containers.PostgreSQLContainer;
import org.testcontainers.junit.jupiter.Container;
import org.testcontainers.junit.jupiter.Testcontainers;

import static org.springframework.security.test.web.servlet.request.SecurityMockMvcRequestPostProcessors.csrf;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.*;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

@SpringBootTest
@AutoConfigureMockMvc
@Testcontainers
class SessionSecurityTest {
    @Container
    static final PostgreSQLContainer<?> postgres = new PostgreSQLContainer<>("postgres:16");

    @DynamicPropertySource
    static void properties(DynamicPropertyRegistry registry) {
        registry.add("spring.datasource.url", postgres::getJdbcUrl);
        registry.add("spring.datasource.username", postgres::getUsername);
        registry.add("spring.datasource.password", postgres::getPassword);
        registry.add("spring.flyway.enabled", () -> "true");
        registry.add("server.servlet.session.cookie.secure", () -> "false");
    }

    @Autowired MockMvc mvc;
    @Autowired JdbcTemplate jdbc;
    @Autowired PasswordEncoder passwords;
    @Autowired RegistrationService registration;
    private long account;

    @BeforeEach
    void setup() {
        jdbc.update("TRUNCATE collaboration.account_invitation, collaboration.institution RESTART IDENTITY CASCADE");
        long institution = jdbc.queryForObject("INSERT INTO collaboration.institution(name,active) VALUES ('Test University',true) RETURNING id",Long.class);
        jdbc.update("INSERT INTO collaboration.institution_domain(domain,institution_id,approved,approval_evidence) VALUES ('test.ac.uk',?,true,'Fixture')",institution);
        account = jdbc.queryForObject("INSERT INTO collaboration.user_account(email,email_domain,institution_id,password_hash,email_verified_at,approved_at,status) VALUES ('researcher@test.ac.uk','test.ac.uk',?,?,now(),now(),'ACTIVE') RETURNING id",Long.class,institution,passwords.encode("fixture passphrase"));
        jdbc.update("INSERT INTO collaboration.researcher_profile(account_id,display_name) VALUES (?,'Fixture researcher')",account);
        jdbc.update("INSERT INTO collaboration.user_role(account_id,role) VALUES (?,'RESEARCHER')",account);
    }

    @Test
    void sessionRequiresApprovalAndCsrfAndIsRevokedAfterSuspension() throws Exception {
        mvc.perform(get("/api/auth/me")).andExpect(status().isUnauthorized());
        mvc.perform(post("/api/auth/login").param("username","researcher@test.ac.uk").param("password","fixture passphrase")).andExpect(status().isForbidden());
        MockHttpSession session = (MockHttpSession)mvc.perform(post("/api/auth/login").with(csrf()).param("username","researcher@test.ac.uk").param("password","fixture passphrase"))
                .andExpect(status().isNoContent()).andReturn().getRequest().getSession(false);
        mvc.perform(get("/api/auth/me").session(session)).andExpect(status().isOk()).andExpect(jsonPath("$.profile.displayName").value("Fixture researcher"));
        mvc.perform(get("/api/catalogue/findings")).andExpect(status().isUnauthorized());
        mvc.perform(get("/api/catalogue/recogniser")).andExpect(status().isUnauthorized());
        mvc.perform(get("/api/catalogue/findings").session(session)).andExpect(status().isNoContent());
        mvc.perform(get("/api/catalogue/recogniser").session(session)).andExpect(status().isNoContent());
        mvc.perform(post("/api/catalogue/recognise").session(session).contentType("image/jpeg")).andExpect(status().isForbidden());
        mvc.perform(post("/api/catalogue/recognise").session(session).contentType("image/jpeg").with(csrf())).andExpect(status().isServiceUnavailable());
        mvc.perform(get("/research/observations").session(session)).andExpect(status().isForbidden());
        mvc.perform(get("/api/reviews/pending").session(session)).andExpect(status().isForbidden());
        jdbc.update("UPDATE collaboration.user_account SET status='SUSPENDED' WHERE id=?",account);
        mvc.perform(get("/api/auth/me").session(session)).andExpect(status().isUnauthorized());
        mvc.perform(post("/api/auth/login").with(csrf()).param("username","researcher@test.ac.uk").param("password","fixture passphrase")).andExpect(status().isUnauthorized());
    }

    @Test
    void invitationIsAddressBoundSingleUseAndRequiresApproval() throws Exception {
        String code=VerificationToken.generate();
        jdbc.update("INSERT INTO collaboration.account_invitation(digest,email,delivery_evidence,expires_at) VALUES (?,?,'Fixture',now()+interval '30 minutes')",VerificationToken.digest(code),"invited@test.ac.uk");
        org.junit.jupiter.api.Assertions.assertFalse(registration.registerInvited("other@test.ac.uk","Other","another passphrase",code));
        org.junit.jupiter.api.Assertions.assertTrue(registration.registerInvited("invited@test.ac.uk","Invited","another passphrase",code));
        org.junit.jupiter.api.Assertions.assertFalse(registration.registerInvited("invited@test.ac.uk","Invited","another passphrase",code));
        mvc.perform(post("/api/auth/login").with(csrf()).param("username","invited@test.ac.uk").param("password","another passphrase")).andExpect(status().isUnauthorized());
        String expired=VerificationToken.generate();
        jdbc.update("INSERT INTO collaboration.account_invitation(digest,email,delivery_evidence,created_at,expires_at) VALUES (?,?,'Fixture',now()-interval '60 minutes',now()-interval '30 minutes')",VerificationToken.digest(expired),"expired@test.ac.uk");
        org.junit.jupiter.api.Assertions.assertFalse(registration.registerInvited("expired@test.ac.uk","Expired","another passphrase",expired));
        mvc.perform(get("/api/auth/capabilities")).andExpect(status().isOk()).andExpect(jsonPath("$.registrationMode").value("disabled"));
    }

    @Test
    void accountVerificationDoesNotBypassManualApproval() throws Exception {
        var result = registration.register("new@test.ac.uk","New researcher","another passphrase").orElseThrow();
        org.junit.jupiter.api.Assertions.assertTrue(registration.verify(result.token()));
        org.junit.jupiter.api.Assertions.assertFalse(registration.verify(result.token()));
        org.junit.jupiter.api.Assertions.assertTrue(registration.register("outside@test.ac.uk.evil.invalid","Outside","another passphrase").isEmpty());
        mvc.perform(post("/api/auth/login").with(csrf()).param("username","new@test.ac.uk").param("password","another passphrase")).andExpect(status().isUnauthorized());
    }
}
