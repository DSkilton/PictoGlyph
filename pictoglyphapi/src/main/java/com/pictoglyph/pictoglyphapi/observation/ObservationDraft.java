package com.pictoglyph.pictoglyphapi.observation;

import com.fasterxml.jackson.databind.JsonNode;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Positive;
import jakarta.validation.constraints.Size;

public record ObservationDraft(@NotNull @Valid ObservationGeometry geometry, @Positive Long scriptId,
        @Positive Long languageId, @Positive Long symbolIdentityId, @NotNull ObservationStatus status,
        @NotBlank @Size(max = 200) String reviewer, @NotBlank @Size(max = 8000) String evidence,
        @NotNull JsonNode metadataAssertions) {
    public void validateAssertions() {
        if (metadataAssertions == null || !metadataAssertions.isArray() || metadataAssertions.size() > 100 || metadataAssertions.toString().length() > 100_000) {
            throw new IllegalArgumentException("Metadata assertions must be a bounded JSON array");
        }
        for (JsonNode assertion : metadataAssertions) {
            if (!assertion.isObject() || !nonblank(assertion, "field") || !nonblank(assertion, "evidence") || !nonblank(assertion, "status")) {
                throw new IllegalArgumentException("Each assertion requires field, status and evidence");
            }
            String status = assertion.path("status").asText();
            if (!java.util.Set.of("SOURCE_RECORDED", "UNCERTAIN", "NOT_RECORDED", "NOT_APPLICABLE", "MODEL_SUGGESTED", "VERIFIED").contains(status)) {
                throw new IllegalArgumentException("Unsupported assertion status");
            }
            if (!assertion.has("value")) {
                throw new IllegalArgumentException("Each assertion requires a value (null when not recorded)");
            }
            if (status.equals("VERIFIED") && !nonblank(assertion, "reviewer")) {
                throw new IllegalArgumentException("Verified assertions require an explicit reviewer");
            }
        }
        if (symbolIdentityId != null && scriptId == null) {
            throw new IllegalArgumentException("Symbol identity requires a script");
        }
    }

    private static boolean nonblank(JsonNode node, String field) {
        return node.path(field).isTextual() && !node.path(field).asText().isBlank();
    }
}
