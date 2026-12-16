package com.pictoglyph.collaboration;

import org.flywaydb.core.Flyway;
import org.junit.jupiter.api.Test;
import org.testcontainers.containers.PostgreSQLContainer;
import org.testcontainers.junit.jupiter.Container;
import org.testcontainers.junit.jupiter.Testcontainers;

import java.sql.DriverManager;
import java.sql.SQLException;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

@Testcontainers
class SchemaMigrationTest {
    @Container
    static final PostgreSQLContainer<?> postgres = new PostgreSQLContainer<>("postgres:16");

    @Test
    void protectsPublishedEvidenceAndContributionIdentity() throws Exception {
        Flyway flyway = Flyway.configure().dataSource(postgres.getJdbcUrl(), postgres.getUsername(), postgres.getPassword()).defaultSchema("collaboration").schemas("collaboration").load();
        assertEquals(4, flyway.migrate().migrationsExecuted);
        assertEquals(0, flyway.migrate().migrationsExecuted);
        try (var connection = DriverManager.getConnection(postgres.getJdbcUrl(), postgres.getUsername(), postgres.getPassword()); var statement = connection.createStatement()) {
            statement.execute("INSERT INTO collaboration.institution(name,active) VALUES ('Test University',true)");
            statement.execute("INSERT INTO collaboration.institution_domain(domain,institution_id,approved,approval_evidence) VALUES ('example.ac.uk',1,true,'Fixture')");
            statement.execute("INSERT INTO collaboration.user_account(email,email_domain,institution_id,password_hash) VALUES ('a@example.ac.uk','example.ac.uk',1,'fixture'),('b@example.ac.uk','example.ac.uk',1,'fixture')");
            statement.execute("INSERT INTO collaboration.publication_release(release_key,manifest_sha256,source_version) VALUES ('test-release',repeat('a',64),'fixture')");
            statement.execute("INSERT INTO collaboration.published_observation(release_id,source_observation_id,source_revision,source_sha256,crop_sha256,source_citation,rights_evidence,metadata_assertions) VALUES (1,42,1,repeat('b',64),repeat('c',64),'Fixture','Fixture clearance','[]')");
            statement.execute("UPDATE collaboration.publication_release SET status='PUBLISHED',published_at=now() WHERE id=1");
            assertThrows(SQLException.class, () -> statement.execute("UPDATE collaboration.published_observation SET source_citation='changed' WHERE id=1"));
            assertThrows(SQLException.class, () -> statement.execute("INSERT INTO collaboration.published_observation(release_id,source_observation_id,source_revision,source_sha256,crop_sha256,source_citation,rights_evidence,metadata_assertions) VALUES (1,43,1,repeat('b',64),repeat('c',64),'Fixture','Fixture','[]')"));
            statement.execute("INSERT INTO collaboration.metadata_contribution(observation_id,contributor_id,field_key) VALUES (1,1,'material')");
            statement.execute("INSERT INTO collaboration.contribution_revision(contribution_id,revision,proposed_value,rationale,confidence) VALUES (1,1,to_jsonb('stone'::text),'Fixture','MODERATE')");
            assertThrows(SQLException.class, () -> statement.execute("INSERT INTO collaboration.contribution_revision(contribution_id,revision,proposed_value,rationale,confidence) VALUES (1,3,to_jsonb('wood'::text),'Fixture','HIGH')"));
            assertThrows(SQLException.class, () -> statement.execute("DELETE FROM collaboration.contribution_revision WHERE contribution_id=1"));
            assertThrows(SQLException.class, () -> statement.execute("UPDATE collaboration.metadata_contribution SET contributor_id=2,version=1 WHERE id=1"));
            statement.execute("UPDATE collaboration.metadata_contribution SET state='SUBMITTED',version=1 WHERE id=1");
            assertThrows(SQLException.class, () -> statement.execute("INSERT INTO collaboration.contribution_review(contribution_id,revision,contributor_id,reviewer_id,decision,reason) VALUES (1,1,1,1,'ACCEPTED','Self review')"));
            statement.execute("INSERT INTO collaboration.contribution_review(contribution_id,revision,contributor_id,reviewer_id,decision,reason) VALUES (1,1,1,2,'ACCEPTED','Independent fixture')");
            assertThrows(SQLException.class, () -> statement.execute("UPDATE collaboration.contribution_review SET reason='changed' WHERE contribution_id=1"));
        }
    }
}
