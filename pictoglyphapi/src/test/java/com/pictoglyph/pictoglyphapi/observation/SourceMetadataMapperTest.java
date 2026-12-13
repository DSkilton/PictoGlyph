package com.pictoglyph.pictoglyphapi.observation;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;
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
}
