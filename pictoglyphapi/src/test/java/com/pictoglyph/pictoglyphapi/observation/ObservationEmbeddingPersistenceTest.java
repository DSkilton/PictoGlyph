package com.pictoglyph.pictoglyphapi.observation;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.datasource.DriverManagerDataSource;
import org.springframework.jdbc.datasource.DataSourceTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.web.server.ResponseStatusException;
import org.testcontainers.containers.PostgreSQLContainer;
import org.testcontainers.junit.jupiter.Container;
import org.testcontainers.junit.jupiter.Testcontainers;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import static org.junit.jupiter.api.Assertions.*;

@Testcontainers(disabledWithoutDocker = true)
class ObservationEmbeddingPersistenceTest {
    @Container static final PostgreSQLContainer<?> postgres = new PostgreSQLContainer<>("postgres:16");

    @Test void persistenceAndCompatibleGallery() throws Exception {
        var dataSource=new DriverManagerDataSource(postgres.getJdbcUrl(),postgres.getUsername(),postgres.getPassword());
        var jdbc=new JdbcTemplate(dataSource);
        try (var connection=dataSource.getConnection(); var statement=connection.createStatement()) {
            statement.execute("CREATE TABLE public.language(id bigint PRIMARY KEY)");
            statement.execute("CREATE TABLE public.research_source_record(id bigint PRIMARY KEY, source_id text, source_url text)");
            statement.execute("CREATE TABLE public.research_image_asset(id bigint PRIMARY KEY, research_source_record_id bigint, image_kind text, rights_statement text)");
            statement.execute("INSERT INTO public.research_source_record VALUES (1,'test-source','https://example.invalid')");
            statement.execute("INSERT INTO public.research_image_asset VALUES (42,1,'sign_reference','test-fixture')");
            Path migration=Path.of("sql/001_observation_foundation.sql");
            if (!Files.exists(migration)) migration=Path.of("pictoglyphapi").resolve(migration);
            statement.execute(Files.readString(migration));
        }
        var mapper=new ObjectMapper();
        var observations=new ObservationRepository(jdbc,mapper);
        var repository=new ObservationEmbeddingRepository(jdbc,mapper,observations);
        var transaction=new TransactionTemplate(new DataSourceTransactionManager(dataSource));
        String hashA="a".repeat(64), hashB="b".repeat(64);
        long idA=fixture(jdbc,hashA),idB=fixture(jdbc,hashB);
        double[] vector=new double[768]; vector[0]=1;
        var profile=profile("cpu","float32");
        var other=profile("cuda","float16");
        assertTrue(transaction.execute(status->repository.persist(idA,2,hashA,profile,vector)).created());
        assertFalse(transaction.execute(status->repository.persist(idA,2,hashA,profile,vector)).created());
        assertEquals(1,repository.list(idA,2).size());
        assertArrayEquals(vector,repository.vector(idA,2,profile.profileKey()).orElseThrow(),0);
        transaction.execute(status->repository.persist(idB,2,hashB,other,vector));
        assertTrue(repository.candidates(idA,profile.profileKey(),hashA).isEmpty());
        transaction.execute(status->repository.persist(idB,2,hashB,profile,vector));
        assertEquals(idB,repository.candidates(idA,profile.profileKey(),hashA).getFirst().observationId());
        append(jdbc,idB,3,hashB,"REJECTED");
        assertTrue(repository.candidates(idA,profile.profileKey(),hashA).isEmpty());
        assertEquals(2,repository.list(idB,2).size());
        assertThrows(ResponseStatusException.class,()->transaction.execute(status->repository.persist(idB,2,hashB,profile,vector)));
    }

    private static long fixture(JdbcTemplate jdbc,String hash) {
        jdbc.update("INSERT INTO public.observation_crop VALUES (?,2,2,decode('00','hex'))",hash);
        long id=jdbc.queryForObject("INSERT INTO public.inscription_observation(image_asset_id,source_sha256) VALUES (42,?) RETURNING id",Long.class,hash);
        append(jdbc,id,1,hash,"CANDIDATE");
        append(jdbc,id,2,hash,"CONFIRMED_SINGLE_SIGN");
        return id;
    }

    private static void append(JdbcTemplate jdbc,long id,int revision,String hash,String status) {
        jdbc.update("INSERT INTO public.observation_revision(observation_id,revision,source_width,source_height,x,y,width,height,crop_sha256,status,reviewer,evidence,metadata_assertions) VALUES (?,?,10,10,0,0,2,2,?,?,'test','test','[]')",id,revision,hash,status);
    }

    private static ObservationEmbeddingContract.Profile profile(String device,String dtype) {
        String config="{\"model\":\""+ObservationEmbeddingContract.MODEL+"\",\"revision\":\""+ObservationEmbeddingContract.REVISION+"\",\"representation\":\"RAW_VISUAL\",\"dimension\":768,\"input\":\"RGB\",\"layout\":\"CHW\",\"normalization\":\"l2\",\"device\":\""+device+"\",\"dtype\":\""+dtype+"\",\"encoderSha256\":\""+"a".repeat(64)+"\",\"runtime\":{}}";
        String hash=ObservationEmbeddingContract.sha(config.getBytes(StandardCharsets.UTF_8));
        return new ObservationEmbeddingContract.Profile("siglip2-rgb-"+hash,ObservationEmbeddingContract.MODEL,ObservationEmbeddingContract.REVISION,"RAW_VISUAL",768,config,hash);
    }
}
