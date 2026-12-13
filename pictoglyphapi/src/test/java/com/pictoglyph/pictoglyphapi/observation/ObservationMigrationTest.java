package com.pictoglyph.pictoglyphapi.observation;

import org.junit.jupiter.api.Test;
import org.testcontainers.containers.PostgreSQLContainer;
import org.testcontainers.junit.jupiter.Container;
import org.testcontainers.junit.jupiter.Testcontainers;
import java.sql.DriverManager;
import java.sql.SQLException;
import java.nio.file.Files;
import java.nio.file.Path;
import static org.junit.jupiter.api.Assertions.*;

@Testcontainers(disabledWithoutDocker = true)
class ObservationMigrationTest {
    @Container static final PostgreSQLContainer<?> postgres = new PostgreSQLContainer<>("postgres:16");

    @Test
    void migrationRetainsExistingDataAndEnforcesHistory() throws Exception {
        try (var connection = DriverManager.getConnection(postgres.getJdbcUrl(), postgres.getUsername(), postgres.getPassword());
             var statement = connection.createStatement()) {
            statement.execute("CREATE TABLE public.language(id bigint PRIMARY KEY)");
            statement.execute("CREATE TABLE public.research_image_asset(id bigint PRIMARY KEY)");
            statement.execute("INSERT INTO public.research_image_asset VALUES (42)");
            Path migration = Path.of("sql/001_observation_foundation.sql");
            if (!Files.exists(migration)) migration = Path.of("pictoglyphapi").resolve(migration);
            String script = Files.readString(migration);
            statement.execute(script);
            String hash = "a".repeat(64);
            statement.execute("INSERT INTO public.inscription_observation(image_asset_id,source_sha256) VALUES (42,'" + hash + "')");
            statement.execute("INSERT INTO public.observation_crop VALUES ('" + hash + "',2,2,decode('00','hex'))");
            String prefix = "INSERT INTO public.observation_revision(observation_id,revision,source_width,source_height,x,y,width,height,crop_sha256,status,reviewer,evidence,metadata_assertions) VALUES (1,";
            String suffix = ",10,10,0,0,2,2,'" + hash + "','CANDIDATE','test','test','[]')";
            statement.execute(prefix + "1" + suffix);
            assertThrows(SQLException.class, () -> statement.execute(prefix + "3" + suffix));
            statement.execute(prefix + "2" + suffix);
            assertThrows(SQLException.class, () -> statement.execute("UPDATE public.observation_revision SET reviewer='changed'"));
            assertThrows(SQLException.class, () -> statement.execute("DELETE FROM public.inscription_observation"));
            try (var result = statement.executeQuery("SELECT revision FROM public.current_inscription_observation WHERE id=1")) {
                assertTrue(result.next());
                assertEquals(2, result.getInt(1));
            }
            try (var result = statement.executeQuery("SELECT count(*) FROM public.research_image_asset")) {
                assertTrue(result.next());
                assertEquals(1, result.getInt(1));
            }
        }
    }
}
