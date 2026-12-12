package com.pictoglyph.pictoglyphapi.observation;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.pictoglyph.pictoglyphapi.ingestion.research.ResearchRecordService;
import jakarta.persistence.EntityManager;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.datasource.DriverManagerDataSource;
import org.springframework.jdbc.datasource.DataSourceTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.web.server.ResponseStatusException;
import org.testcontainers.containers.PostgreSQLContainer;
import org.testcontainers.junit.jupiter.Container;
import org.testcontainers.junit.jupiter.Testcontainers;
import java.awt.image.BufferedImage;
import javax.imageio.ImageIO;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.Mockito.*;

@Testcontainers(disabledWithoutDocker = true)
class ReviewedObservationImportPersistenceTest {
    @Container static final PostgreSQLContainer<?> postgres = new PostgreSQLContainer<>("postgres:16");
    @TempDir Path root;

    @Test void existingAssetImportIsIdempotentAndPreservesHistory() throws Exception {
        var ds=new DriverManagerDataSource(postgres.getJdbcUrl(),postgres.getUsername(),postgres.getPassword());
        var jdbc=new JdbcTemplate(ds);
        try(var connection=ds.getConnection(); var statement=connection.createStatement()) {
            statement.execute("CREATE TABLE public.language(id bigint PRIMARY KEY)");
            statement.execute("CREATE TABLE public.research_source_record(id bigint PRIMARY KEY, source_id text, record_type text, record_key text, source_url text, archaeological_context jsonb, raw_record jsonb)");
            statement.execute("CREATE TABLE public.research_image_asset(id bigint PRIMARY KEY, research_source_record_id bigint, image_kind text, rights_statement text, source_path text, sha256 text, asset_key text)");
            statement.execute("INSERT INTO public.research_source_record VALUES (1,'cretan-hieroglyphic','IMAGE_ONLY','image:test','https://example.invalid','{\"script\":\"Cretan Hieroglyphic\"}'::jsonb,'{}'::jsonb)");
            Path migration=Path.of("sql/001_observation_foundation.sql");
            if (!Files.exists(migration)) migration=Path.of("pictoglyphapi").resolve(migration);
            statement.execute(Files.readString(migration));
        }
        Path image=root.resolve("sign.png"); ImageIO.write(new BufferedImage(8,9,BufferedImage.TYPE_INT_RGB),"png",image.toFile());
        String hash=ObservationImageReader.sha256(Files.readAllBytes(image));
        jdbc.update("INSERT INTO public.research_image_asset VALUES (42,1,'sign_reference','fixture',?,?,?)",image.toRealPath().toString(),hash,"fixture");
        var mapper=new ObjectMapper(); var repository=new ObservationRepository(jdbc,mapper); var observations=new ObservationService(repository,root.toString());
        var research=mock(ResearchRecordService.class); var entityManager=mock(EntityManager.class);
        var service=new ReviewedObservationImportService(jdbc,mapper,observations,research,entityManager,root.toString(),true);
        var raw=mapper.createObjectNode().put("image_sha256",hash).put("collection","fixture").put("partition","unassigned").put("source_partition","train");
        var request=new ReviewedObservationImportService.Request(image.toString(),hash,"fixture","a".repeat(64),image.toUri().toString(),raw,new ObservationGeometry(0,0,8,9),"Reviewer","Fixture single sign","Fixture local rights",true,"cretan-hieroglyphic",Map.of("material","clay"),"Fixture source");
        var tx=new TransactionTemplate(new DataSourceTransactionManager(ds));
        var first=tx.execute(status->service.importReviewed(request));
        var second=tx.execute(status->service.importReviewed(request));
        assertTrue(first.created()); assertFalse(second.created()); assertEquals(first.observation().id(),second.observation().id());
        assertEquals(2,second.observation().revision()); assertEquals(ObservationStatus.CONFIRMED_SINGLE_SIGN,second.observation().status());
        assertEquals(2,observations.history(first.observation().id()).size());
        assertEquals(1,jdbc.queryForObject("SELECT count(*) FROM public.inscription_observation",Integer.class));
        assertFalse(second.observation().trainingApproved()); verifyNoInteractions(research);
        var prior=second.observation();
        tx.execute(status->observations.revise(prior.id(),2,new ObservationDraft(prior.geometry(),prior.scriptId(),null,null,ObservationStatus.REJECTED,"Reviewer","Rejected",prior.metadataAssertions())));
        assertThrows(ResponseStatusException.class,()->tx.execute(status->service.importReviewed(request)));
        assertEquals(3,observations.history(prior.id()).size());
    }
}
