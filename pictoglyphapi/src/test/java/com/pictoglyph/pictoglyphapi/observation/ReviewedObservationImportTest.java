package com.pictoglyph.pictoglyphapi.observation;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;
import java.util.Map;
import static org.junit.jupiter.api.Assertions.*;

class ReviewedObservationImportTest {
    private final ObjectMapper mapper = new ObjectMapper();

    private ReviewedObservationImportService.Request request(boolean allowed, String partition, String script) {
        return request(allowed, partition, script, Map.of(), null);
    }

    private ReviewedObservationImportService.Request request(boolean allowed, String partition, String script, Map<String,String> context, String evidence) {
        String hash="a".repeat(64);
        var raw=mapper.createObjectNode().put("image_sha256",hash).put("collection","fixture").put("partition","unassigned").put("source_partition",partition).put("source_script_hint","Cretan Hieroglyphic");
        raw.putObject("source_row_metadata").put("material","clay").put("gardiner_label","G17").put("period","-");
        return new ReviewedObservationImportService.Request("/data/sign.png",hash,"fixture",hash,"file:///data/sign.png",raw,new ObservationGeometry(0,0,8,9),"Reviewer","One sign","Fixture rights",allowed,script,context,evidence);
    }

    @Test void rejectsNoPermissionOrReservedOrInvalidScript() {
        assertThrows(IllegalArgumentException.class,()->ReviewedObservationImportService.validate(request(false,"train",null)));
        assertThrows(IllegalArgumentException.class,()->ReviewedObservationImportService.validate(request(true,"reserved",null)));
        assertThrows(IllegalArgumentException.class,()->ReviewedObservationImportService.validate(request(true,"train","Invalid Script")));
        assertDoesNotThrow(()->ReviewedObservationImportService.validate(request(true,"train",null)));
    }

    @Test void artefactDetailsStillRequireSourceEvidence() {
        var context = Map.of("material", "clay", "current_institution", "Example archive", "discovery_date", "1900",
                "source_dataset", "Catalogue", "provenance_notes", "Site register");
        assertDoesNotThrow(() -> ReviewedObservationImportService.validate(request(true, "train", null, context, "Field notes")));
        assertThrows(IllegalArgumentException.class, () -> ReviewedObservationImportService.validate(request(true, "train", null, context, null)));
        assertThrows(IllegalArgumentException.class, () -> ReviewedObservationImportService.validate(request(true, "train", null, Map.of("unrecognized", "value"), "Field notes")));
    }

    @Test void retainsSourceMetadataWithoutVerification() {
        var assertions=mapper.createArrayNode();
        ReviewedObservationImportService.appendSourceAssertions(assertions,request(true,"train",null));
        assertEquals(3,assertions.size());
        for (var a:assertions) {
            assertEquals("SOURCE_RECORDED",a.get("status").asText());
            assertEquals("EXPLORATORY_SOURCE_HINT",a.get("scope").asText());
            assertTrue(a.get("evidence").asText().startsWith("exploratory:fixture/"));
            assertNotEquals("period",a.get("field").asText());
        }
    }
}
