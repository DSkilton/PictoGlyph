package com.pictoglyph.collaboration.identity;

import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.mock.mockito.MockBean;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.mail.SimpleMailMessage;
import org.springframework.mail.javamail.JavaMailSender;
import org.springframework.mock.web.MockHttpSession;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.test.web.servlet.MockMvc;
import org.testcontainers.containers.PostgreSQLContainer;
import org.testcontainers.junit.jupiter.Container;
import org.testcontainers.junit.jupiter.Testcontainers;

import java.util.regex.Pattern;
import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.Mockito.*;
import static org.springframework.security.test.web.servlet.request.SecurityMockMvcRequestPostProcessors.csrf;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.*;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

@SpringBootTest(properties={"collaboration.registration.enabled=true","collaboration.mail.from=accounts@example.invalid","spring.mail.host=mail.example.invalid","management.health.mail.enabled=false"})
@AutoConfigureMockMvc
@Testcontainers
class EmailOnboardingTest {
    @Container static final PostgreSQLContainer<?> postgres=new PostgreSQLContainer<>("postgres:16");
    @DynamicPropertySource static void properties(DynamicPropertyRegistry registry) {
        registry.add("spring.datasource.url",postgres::getJdbcUrl);
        registry.add("spring.datasource.username",postgres::getUsername);
        registry.add("spring.datasource.password",postgres::getPassword);
        registry.add("spring.flyway.enabled",()->"true");
    }
    @Autowired MockMvc mvc;
    @Autowired JdbcTemplate jdbc;
    @MockBean JavaMailSender mail;

    @Test void emailVerificationApprovalAndPasswordReset() throws Exception {
        long institution=jdbc.queryForObject("INSERT INTO collaboration.institution(name,active) VALUES ('Mail fixture',true) RETURNING id",Long.class);
        jdbc.update("INSERT INTO collaboration.institution_domain(domain,institution_id,approved,approval_evidence) VALUES ('test.ac.uk',?,true,'Fixture')",institution);
        mvc.perform(post("/api/auth/register").with(csrf()).contentType("application/json").content("""
                {"email":"user@test.ac.uk","displayName":"Mail fixture","password":"first passphrase"}
                """)).andExpect(status().isAccepted()).andExpect(content().string(""));
        String code=deliveredCode();
        mvc.perform(post("/api/auth/verify-email").with(csrf()).contentType("application/json").content("{\"code\":\""+code+"\"}")).andExpect(status().isNoContent());
        mvc.perform(post("/api/auth/verify-email").with(csrf()).contentType("application/json").content("{\"code\":\""+code+"\"}")).andExpect(status().isBadRequest());
        mvc.perform(post("/api/auth/login").with(csrf()).param("username","user@test.ac.uk").param("password","first passphrase")).andExpect(status().isUnauthorized());
        jdbc.update("UPDATE collaboration.user_account SET status='ACTIVE',approved_at=now() WHERE email='user@test.ac.uk'");
        var session=(MockHttpSession)mvc.perform(post("/api/auth/login").with(csrf()).param("username","user@test.ac.uk").param("password","first passphrase")).andExpect(status().isNoContent()).andReturn().getRequest().getSession(false);
        clearInvocations(mail);
        mvc.perform(post("/api/auth/request-reset").with(csrf()).contentType("application/json").content("{\"email\":\"user@test.ac.uk\"}")).andExpect(status().isAccepted());
        String reset=deliveredCode();
        assertNotEquals(code,reset);
        mvc.perform(post("/api/auth/reset-password").with(csrf()).contentType("application/json").content("{\"code\":\""+reset+"\",\"password\":\"second passphrase\"}")).andExpect(status().isNoContent());
        mvc.perform(get("/api/auth/me").session(session)).andExpect(status().isUnauthorized());
        mvc.perform(post("/api/auth/login").with(csrf()).param("username","user@test.ac.uk").param("password","first passphrase")).andExpect(status().isUnauthorized());
        mvc.perform(post("/api/auth/login").with(csrf()).param("username","user@test.ac.uk").param("password","second passphrase")).andExpect(status().isNoContent());
    }
    private String deliveredCode() {
        var message=ArgumentCaptor.forClass(SimpleMailMessage.class);
        verify(mail).send(message.capture());
        assertArrayEquals(new String[]{"user@test.ac.uk"},message.getValue().getTo());
        assertEquals("accounts@example.invalid",message.getValue().getFrom());
        var matcher=Pattern.compile("(?m)^[A-Za-z0-9_-]{43}$").matcher(message.getValue().getText());
        assertTrue(matcher.find());
        return matcher.group();
    }
}
