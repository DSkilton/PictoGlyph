package com.pictoglyph.pictoglyphapi.ingestion;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.pictoglyph.pictoglyphapi.entities.core.Language;
import com.pictoglyph.pictoglyphapi.entities.enums.IngestionStatus;
import com.pictoglyph.pictoglyphapi.ingestion.research.ResearchImageAssetRepository;
import com.pictoglyph.pictoglyphapi.ingestion.research.ResearchImageAssetRequest;
import com.pictoglyph.pictoglyphapi.ingestion.research.ResearchRecordRequest;
import com.pictoglyph.pictoglyphapi.ingestion.research.ResearchRecordService;
import com.pictoglyph.pictoglyphapi.ingestion.research.ResearchSourceRecordRepository;
import com.pictoglyph.pictoglyphapi.observation.ObservationRepository;
import com.pictoglyph.pictoglyphapi.repositories.core.LanguageRepository;
import com.pictoglyph.pictoglyphapi.repositories.core.SymbolRepository;
import jakarta.persistence.EntityManager;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.jdbc.AutoConfigureTestDatabase;
import org.springframework.boot.test.autoconfigure.orm.jpa.DataJpaTest;
import org.springframework.boot.testcontainers.service.connection.ServiceConnection;
import org.springframework.context.annotation.Import;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.transaction.annotation.Propagation;
import org.springframework.transaction.annotation.Transactional;
import org.testcontainers.containers.PostgreSQLContainer;
import org.testcontainers.junit.jupiter.Container;
import org.testcontainers.junit.jupiter.Testcontainers;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

import static org.assertj.core.api.Assertions.assertThat;

@DataJpaTest(properties = "spring.jpa.hibernate.ddl-auto=create-drop")
@AutoConfigureTestDatabase(replace = AutoConfigureTestDatabase.Replace.NONE)
@Import({FolderSymbolIngestionService.class, ResearchRecordService.class, ImageChecksumService.class})
@Testcontainers(disabledWithoutDocker = true)
class IngestionPersistenceTest {
    @Container @ServiceConnection
    static final PostgreSQLContainer<?> postgres = new PostgreSQLContainer<>("postgres:16-alpine");

    @Autowired FolderSymbolIngestionService folders;
    @Autowired LanguageRepository languages;
    @Autowired SymbolRepository symbols;
    @Autowired ResearchRecordService research;
    @Autowired ResearchSourceRecordRepository records;
    @Autowired ResearchImageAssetRepository assets;
    @Autowired EntityManager entityManager;
    @Autowired JdbcTemplate jdbc;
    private final ObjectMapper mapper = new ObjectMapper();

    @Test
    @Transactional(propagation = Propagation.NOT_SUPPORTED)
    void mixedFolderCommitsValidImagesAcrossAFailedInsertAndSkipsDuplicatesOnRetry(@TempDir Path folder) throws IOException {
        var language = languages.save(Language.builder().name("Fixture").scriptName("Example").build());
        jdbc.execute("ALTER TABLE symbol ADD CONSTRAINT reject_fixture CHECK (symbol_code <> 'BAD')");
        var image = new BufferedImage(4, 4, BufferedImage.TYPE_INT_RGB);
        ImageIO.write(image, "png", folder.resolve("A 1.PNG").toFile());
        ImageIO.write(image, "png", folder.resolve("bad.png").toFile());
        ImageIO.write(image, "jpg", folder.resolve("last.jpg").toFile());
        Files.writeString(folder.resolve("notes.txt"), "manual review");

        var first = folders.ingestFolder(language.getId(), folder.toString());

        assertThat(first.status()).isEqualTo(IngestionStatus.COMPLETED_WITH_MANUAL_PROCESSING);
        assertThat(first.manualProcessingCount()).isEqualTo(2);
        assertThat(first.importedCount()).isEqualTo(2);
        assertThat(symbols.findAllById(first.createdSymbolIds())).hasSize(2).allSatisfy(symbol -> {
            assertThat(symbol.getLanguage().getId()).isEqualTo(language.getId());
            assertThat(symbol.getSymbolCode()).isIn("A_1", "LAST");
            assertThat(symbol.getImagePath()).isEqualTo(folder.resolve("A_1".equals(symbol.getSymbolCode()) ? "A 1.PNG" : "last.jpg").toString());
        });
        var retry = folders.ingestFolder(language.getId(), folder.toString());
        assertThat(retry.status()).isEqualTo(IngestionStatus.COMPLETED);
        assertThat(retry.importedCount()).isZero();
        assertThat(retry.skippedCount()).isEqualTo(2);
        assertThat(symbols.count()).isEqualTo(2);
    }

    @Test
    void artefactContextSurvivesReloadAndLegacyRowsNeedNoBackfill() {
        var metadata = Map.of("material", "clay", "current_institution", "Example Archive", "discovery_date", "1903-05",
                "source_dataset", "Excavations volume II", "provenance_notes", "Excavation register, page 12");
        var enriched = importAndReload("modern", metadata);
        assertThat(enriched.sourceId()).isEqualTo("lineara-corpus");
        var fields = new TreeMap<String, String>();
        for (var assertion : enriched.suggestedAssertions()) {
            String field = assertion.get("field").asText();
            fields.put(field, assertion.get("value").asText());
            assertThat(assertion.get("status").asText()).isEqualTo("SOURCE_RECORDED");
            assertThat(assertion.get("scope").asText()).isEqualTo("SOURCE_RECORD");
            assertThat(assertion.get("evidence").asText()).isEqualTo("research_source_record:" + enriched.recordId() + "/archaeological_context/" + field);
        }
        assertThat(fields).isEqualTo(metadata);

        var legacy = importAndReload("legacy", Map.of("period", "Late Bronze Age"));
        assertThat(legacy.suggestedAssertions().size()).isEqualTo(1);
        assertThat(legacy.suggestedAssertions().get(0).get("field").asText()).isEqualTo("period");
    }

    private ObservationRepository.SourceContext importAndReload(String key, Map<String, String> metadata) {
        JsonNode context = mapper.valueToTree(metadata);
        var image = new ResearchImageAssetRequest("reference", "https://example.invalid/image", "REMOTE_MUSEUM_IMAGE_REFERENCE", null, null, mapper.createObjectNode());
        var request = new ResearchRecordRequest("lineara-corpus", key, "ARTEFACT", "https://example.invalid/" + key,
                context, mapper.createObjectNode(), mapper.createObjectNode(), List.of(image));
        var response = research.importRecord(request);
        entityManager.flush();
        entityManager.clear();

        var stored = records.findById(response.recordId()).orElseThrow();
        assertThat(stored.getArchaeologicalContext()).isEqualTo(context);
        var asset = assets.findByResearchSourceRecord_IdAndAssetKey(stored.getId(), "reference").orElseThrow();
        return new ObservationRepository(jdbc, mapper).context(asset.getId()).orElseThrow();
    }
}
