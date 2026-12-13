package com.pictoglyph.pictoglyphapi.observation;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class ObservationDraftTest {
    private final ObjectMapper mapper = new ObjectMapper();

    @Test
    void unknownIdentityAndLanguageAreValid() {
        var draft = new ObservationDraft(new ObservationGeometry(0, 0, 1, 1), null, null, null,
                ObservationStatus.CANDIDATE, "reviewer", "manual selection", mapper.createArrayNode());
        assertDoesNotThrow(draft::validateAssertions);
    }

    @Test
    void verifiedAssertionRequiresReviewer() throws Exception {
        var assertions = mapper.readTree("[{\"field\":\"material\",\"value\":\"clay\",\"status\":\"VERIFIED\",\"evidence\":\"source\"}]");
        var draft = new ObservationDraft(new ObservationGeometry(0, 0, 1, 1), null, null, null,
                ObservationStatus.CANDIDATE, "reviewer", "manual selection", assertions);
        assertThrows(IllegalArgumentException.class, draft::validateAssertions);
    }

    @Test
    void identityRequiresScript() {
        var draft = new ObservationDraft(new ObservationGeometry(0, 0, 1, 1), null, null, 1L,
                ObservationStatus.CANDIDATE, "reviewer", "manual selection", mapper.createArrayNode());
        assertThrows(IllegalArgumentException.class, draft::validateAssertions);
    }
}
