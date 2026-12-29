package com.pictoglyph.pictoglyphapi.agent.context;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.pictoglyph.pictoglyphapi.entities.core.Language;
import com.pictoglyph.pictoglyphapi.entities.core.Symbol;
import com.pictoglyph.pictoglyphapi.entities.enums.ReviewStatus;
import com.pictoglyph.pictoglyphapi.ingestion.research.ResearchSourceRecord;
import com.pictoglyph.pictoglyphapi.ingestion.research.ResearchSourceRecordRepository;
import com.pictoglyph.pictoglyphapi.repositories.core.LanguageRepository;
import com.pictoglyph.pictoglyphapi.repositories.core.SymbolRepository;
import jakarta.persistence.EntityManager;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.jdbc.AutoConfigureTestDatabase;
import org.springframework.boot.test.autoconfigure.orm.jpa.DataJpaTest;
import org.springframework.boot.testcontainers.service.connection.ServiceConnection;
import org.springframework.context.annotation.Import;
import org.testcontainers.containers.PostgreSQLContainer;
import org.testcontainers.junit.jupiter.Container;
import org.testcontainers.junit.jupiter.Testcontainers;

import static org.assertj.core.api.Assertions.assertThat;

@DataJpaTest(properties = "spring.jpa.hibernate.ddl-auto=create-drop")
@AutoConfigureTestDatabase(replace = AutoConfigureTestDatabase.Replace.NONE)
@Import({ContextSourceReader.class, ContextReviewService.class, MetadataEnrichmentService.class})
@Testcontainers(disabledWithoutDocker = true)
class MetadataEnrichmentPersistenceTest {
    @Container @ServiceConnection
    static final PostgreSQLContainer<?> postgres = new PostgreSQLContainer<>("postgres:16-alpine");

    @Autowired MetadataEnrichmentTool tool;
    @Autowired ContextReviewService reviews;
    @Autowired ContextEvidenceRepository evidence;
    @Autowired ResearchSourceRecordRepository records;
    @Autowired LanguageRepository languages;
    @Autowired SymbolRepository symbols;
    @Autowired EntityManager entityManager;
    private final ObjectMapper mapper = new ObjectMapper();

    @Test
    void conflictingContextsRequireIndependentReviewAndReprocessingPreservesDecisions() {
        var record = new ResearchSourceRecord();
        record.setRecordType("ARTEFACT");
        record.setSourceId("fixture");
        record.setRecordKey("tablet:17");
        record.setSourceUrl("https://example.invalid/17");
        var context = mapper.createObjectNode().put("usage", "administrative");
        record.setArchaeologicalContext(context);
        record.setRawRecord(mapper.createObjectNode().put("objectName", "Funerary tablet"));
        record.setProvenance(mapper.createObjectNode().put("trainingDataApproved", false));
        long id = records.save(record).getId();

        var pending = tool.suggest(ContextTarget.ARTEFACT, id);
        assertThat(pending).extracting(ContextSuggestion::suggestedContext).containsExactly(ContextType.ADMINISTRATIVE, ContextType.FUNERARY);
        assertThat(pending).allMatch(ContextSuggestion::requiresHumanReview);
        assertThat(pending).allMatch(item -> record.getSourceUrl().equals(item.evidenceSource()));
        assertThat(tool.suggest(ContextTarget.INSCRIPTION, id)).isEmpty();
        assertThat(tool.approved(ContextTarget.ARTEFACT, id)).isEmpty();
        assertThat(tool.suggest(ContextTarget.ARTEFACT, id)).isEqualTo(pending);
        assertThat(reviews.pending(ContextTarget.ARTEFACT, id)).isEqualTo(pending);

        var accepted = reviews.review(pending.getFirst().id(), ReviewStatus.APPROVED, "Reviewer", "Matches original register");
        reviews.review(pending.getLast().id(), ReviewStatus.REJECTED, "Reviewer", "Label refers to adjacent object");
        entityManager.flush();
        entityManager.clear();

        assertThat(tool.suggest(ContextTarget.ARTEFACT, id)).isEmpty();
        assertThat(tool.approved(ContextTarget.ARTEFACT, id)).containsExactly(accepted);
        assertThat(tool.approved(ContextTarget.SYMBOL, id)).isEmpty();
        assertThat(reviews.pending(ContextTarget.ARTEFACT, id)).isEmpty();
        var rejected = evidence.findById(pending.getLast().id()).orElseThrow();
        assertThat(rejected.getStatus()).isEqualTo(ReviewStatus.REJECTED);
        assertThat(rejected.getReviewReason()).isEqualTo("Label refers to adjacent object");
        var original = records.findById(id).orElseThrow();
        assertThat(original.getArchaeologicalContext()).isEqualTo(context);
        assertThat(original.getProvenance().get("trainingDataApproved").booleanValue()).isFalse();
    }

    @Test
    void derivesOnlyCitedLanguageAndSymbolCuesAndKeepsTheTwoTargetsSeparate() {
        var notes = mapper.createObjectNode().put("sourceReference", "Catalogue A, page 8").put("contextType", "Literary");
        var language = languages.save(Language.builder().name("Coptic").scriptName("Coptic").notes(notes).build());
        var metadata = mapper.createObjectNode().put("apiUrl", "https://example.invalid/catalogue");
        metadata.putObject("sourceItem").put("usage", "legal");
        var symbol = symbols.save(Symbol.builder().language(language).imagePath("a.png").symbolCode("A").meta(metadata).build());
        var uncited = languages.save(Language.builder().name("Bengali").scriptName("Bangla").notes(mapper.createObjectNode().put("usage", "Trade")).build());

        var suggestions = tool.suggest(ContextTarget.LANGUAGE, language.getId());
        assertThat(suggestions).extracting(ContextSuggestion::suggestedContext).containsExactly(ContextType.LITERARY);
        assertThat(tool.suggest(ContextTarget.LANGUAGE, uncited.getId())).isEmpty();
        assertThat(tool.suggest(ContextTarget.SYMBOL, symbol.getId())).extracting(ContextSuggestion::suggestedContext).containsExactly(ContextType.LEGAL);
        var approved = reviews.review(suggestions.getFirst().id(), ReviewStatus.APPROVED, "Reviewer", "Checked catalogue");
        assertThat(tool.approved(ContextTarget.LANGUAGE, language.getId())).containsExactly(approved);
        assertThat(tool.approved(ContextTarget.SYMBOL, symbol.getId())).isEmpty();
    }
}
