package com.pictoglyph.collaboration.contribution;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.pictoglyph.collaboration.catalogue.CatalogueService;
import com.pictoglyph.collaboration.identity.RegistrationService;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.security.crypto.password.PasswordEncoder;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.web.server.ResponseStatusException;
import org.testcontainers.containers.PostgreSQLContainer;
import org.testcontainers.junit.jupiter.Container;
import org.testcontainers.junit.jupiter.Testcontainers;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

@SpringBootTest
@Testcontainers
class ContributionWorkflowTest {
    @Container static final PostgreSQLContainer<?> postgres=new PostgreSQLContainer<>("postgres:16");

    @DynamicPropertySource
    static void properties(DynamicPropertyRegistry registry) {
        registry.add("spring.datasource.url",postgres::getJdbcUrl);
        registry.add("spring.datasource.username",postgres::getUsername);
        registry.add("spring.datasource.password",postgres::getPassword);
        registry.add("spring.flyway.enabled",()->"true");
    }

    @Autowired JdbcTemplate jdbc;
    @Autowired ObjectMapper mapper;
    @Autowired CatalogueService catalogue;
    @Autowired ContributionService contributions;
    @Autowired PasswordEncoder passwords;

    private long researcher,reviewer,observation,release;

    @BeforeEach void fixture() {
        jdbc.update("TRUNCATE collaboration.publication_release,collaboration.institution RESTART IDENTITY CASCADE");
        long institution=jdbc.queryForObject("INSERT INTO collaboration.institution(name,active) VALUES ('Fixture',true) RETURNING id",Long.class);
        jdbc.update("INSERT INTO collaboration.institution_domain(domain,institution_id,approved,approval_evidence) VALUES ('example.ac.uk',?,true,'Fixture')",institution);
        researcher=account("researcher@example.ac.uk",institution);
        reviewer=account("reviewer@example.ac.uk",institution);
        jdbc.update("INSERT INTO collaboration.user_role(account_id,role) VALUES (?,'RESEARCHER'),(?,'REVIEWER'),(?,'REVIEWER')",researcher,researcher,reviewer);
        release=jdbc.queryForObject("INSERT INTO collaboration.publication_release(release_key,manifest_sha256,source_version) VALUES ('fixture',repeat('a',64),'test') RETURNING id",Long.class);
        observation=jdbc.queryForObject("INSERT INTO collaboration.published_observation(release_id,source_observation_id,source_revision,source_sha256,crop_sha256,script_key,source_citation,rights_evidence,metadata_assertions) VALUES (?,42,2,repeat('b',64),repeat('c',64),'egyptian-hieroglyphic','Fixture','Fixture rights','[]') RETURNING id",Long.class,release);
    }

    private long account(String email,long institution) {
        return jdbc.queryForObject("INSERT INTO collaboration.user_account(email,email_domain,institution_id,password_hash,email_verified_at,approved_at,status) VALUES (?,'example.ac.uk',?,?,now(),now(),'ACTIVE') RETURNING id",Long.class,email,institution,passwords.encode("fixture passphrase"));
    }

    private ContributionDraft draft(String value) {
        return new ContributionDraft(mapper.getNodeFactory().textNode(value),"Fixture explanation","MODERATE",List.of(new ContributionDraft.Citation("Fixture citation","p. 1")));
    }

    @Test void preservesOriginalAndRejectsStaleOrUnauthorisedChanges() {
        assertTrue(catalogue.list(null,0,50,null,null).observations().isEmpty());
        jdbc.update("UPDATE collaboration.publication_release SET status='PUBLISHED',published_at=now() WHERE id=?",release);
        assertEquals(1,catalogue.list(null,0,50,"egyptian-hieroglyphic","material").observations().size());
        assertThrows(ResponseStatusException.class,()->contributions.create(researcher,observation,1,"material",draft("stone")));
        var first=contributions.create(researcher,observation,2,"material",draft("stone"));
        assertThrows(ResponseStatusException.class,()->contributions.revise(reviewer,first.id(),first.version(),draft("wood")));
        var revised=contributions.revise(researcher,first.id(),first.version(),draft("limestone"));
        assertThrows(ResponseStatusException.class,()->contributions.submit(researcher,first.id(),first.version()));
        var submitted=contributions.submit(researcher,first.id(),revised.version());
        assertTrue(contributions.pending(researcher,0,50).contributions().isEmpty());
        assertThrows(ResponseStatusException.class,()->contributions.review(researcher,submitted.id(),submitted.version(),"ACCEPTED","Self review"));
        var accepted=contributions.review(reviewer,submitted.id(),submitted.version(),"ACCEPTED","Independent fixture");
        assertEquals("ACCEPTED",accepted.state());
        assertEquals(2,accepted.revision());
        assertEquals(2,jdbc.queryForObject("SELECT count(*) FROM collaboration.contribution_revision WHERE contribution_id=?",Integer.class,first.id()));
        assertEquals(0,catalogue.find(observation).metadataAssertions().size());
        assertTrue(contributions.mine(reviewer,0,50).contributions().isEmpty());
        jdbc.update("UPDATE collaboration.publication_release SET status='WITHDRAWN' WHERE id=?",release);
        assertThrows(ResponseStatusException.class,()->catalogue.find(observation));
    }
}
