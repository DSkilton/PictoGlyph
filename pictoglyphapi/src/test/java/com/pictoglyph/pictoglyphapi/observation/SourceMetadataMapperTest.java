package com.pictoglyph.pictoglyphapi.observation;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;
import java.util.HashMap;
import java.util.Map;
import static org.junit.jupiter.api.Assertions.*;

class SourceMetadataMapperTest {
    private final ObjectMapper mapper = new ObjectMapper();
    private final SourceMetadataMapper strategy = new SourceMetadataMapper();

    @Test
    void metMappingRetainsSourceScopeAndDoesNotInferScript() throws Exception {
        var raw = mapper.readTree("{\"medium\":\"Clay\",\"objectBeginDate\":-664,\"department\":\"Egyptian Art\",\"period\":\"-\"}");
        var result = strategy.map(1, "met-openaccess-metadata", mapper.createObjectNode(), raw);
        assertEquals(2, result.size());
        result.forEach(a -> {
            assertEquals("SOURCE_RECORDED", a.path("status").asText());
            assertEquals("SOURCE_RECORD", a.path("scope").asText());
            assertTrue(a.path("evidence").asText().startsWith("research_source_record:1/raw_record/"));
        });
        assertTrue(strategy.map(1, "unknown-collection", mapper.createObjectNode(), raw).isEmpty());
    }

    @Test
    void ancientMappingDoesNotTreatMissingValuesAsEvidence() throws Exception {
        var context = mapper.readTree("{\"script\":\"Indus\",\"material\":\"-\",\"site\":\"\",\"period\":null}");
        var result = strategy.map(2, "indus-lipi", context, mapper.createObjectNode());
        assertEquals(1, result.size());
        assertEquals("script", result.get(0).path("field").asText());
    }

    @Test
    void discoveryDateAndCurrentInstitutionAreSeparateFromObjectDateAndRecordingInstitution() {
        var raw = mapper.createObjectNode().put("objectDate", "ca. 1400 BCE").put("repository", "Recording archive");
        var context = mapper.createObjectNode().put("discovery_date", "1898").put("current_institution", "Current museum");
        var result = strategy.map(42, "met-openaccess-metadata", context, raw);
        var values = new HashMap<String, String>();
        result.forEach(field -> values.put(field.path("field").asText(), field.path("value").asText()));
        assertEquals(Map.of("source_date_text", "ca. 1400 BCE", "recording_institution", "Recording archive",
                "discovery_date", "1898", "current_institution", "Current museum"), values);

        context.put("discovery_date", "unknown").putNull("current_institution");
        var legacy = strategy.map(42, "met-openaccess-metadata", context, raw);
        assertEquals(2, legacy.size());
        legacy.forEach(field -> assertTrue(field.path("evidence").asText().contains("/raw_record/")));
    }
}
