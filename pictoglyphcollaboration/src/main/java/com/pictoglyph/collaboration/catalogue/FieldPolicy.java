package com.pictoglyph.collaboration.catalogue;

import com.fasterxml.jackson.databind.JsonNode;

import java.util.Set;

public final class FieldPolicy {
    public static final Set<String> FIELDS = Set.of("script", "language", "symbol_identity", "style", "material", "region", "site", "period", "dynasty", "culture", "date_from", "date_to", "source_date_text", "source_country", "source_region", "geography_type", "excavation", "recording_institution", "title", "object_type", "source_inscription_id", "cultural_context", "trade_route", "trade_good");
    public static final Set<String> ASSERTION_STATES = Set.of("SOURCE_RECORDED", "UNCERTAIN", "NOT_RECORDED", "NOT_APPLICABLE", "MODEL_SUGGESTED", "VERIFIED");

    private FieldPolicy() {}

    public static void requireField(String field) {
        if (field == null || !FIELDS.contains(field)) throw new IllegalArgumentException("Unsupported metadata field");
    }

    public static void validateValue(String field, JsonNode value) {
        requireField(field);
        if (value == null || value.isMissingNode()) throw new IllegalArgumentException("Explicit metadata value required");
        if (value.isNull()) return;
        if (field.equals("date_from") || field.equals("date_to")) {
            if (!value.isIntegralNumber() || !value.canConvertToInt()) throw new IllegalArgumentException("Dates must be signed integer years");
            return;
        }
        if (!value.isTextual() || value.asText().isBlank() || value.asText().length() > 2000 || value.asText().codePoints().anyMatch(Character::isISOControl)) throw new IllegalArgumentException("Bounded text metadata required");
    }

    public static void validateAssertions(JsonNode assertions) {
        if (assertions == null || !assertions.isArray() || assertions.size() > 100 || assertions.toString().length() > 100_000) throw new IllegalArgumentException("Invalid assertions");
        for (JsonNode item : assertions) {
            if (!item.isObject()) throw new IllegalArgumentException("Invalid assertion");
            var fields = item.fieldNames();
            while (fields.hasNext()) if (!Set.of("field","value","status","scope","evidence").contains(fields.next())) throw new IllegalArgumentException("Unapproved assertion field");
            String field = item.path("field").asText();
            validateValue(field, item.get("value"));
            if (!ASSERTION_STATES.contains(item.path("status").asText()) || !item.path("evidence").isTextual() || item.path("evidence").asText().isBlank() || item.path("evidence").asText().length() > 4000) throw new IllegalArgumentException("Assertion requires a status and evidence");
            if (item.has("scope") && (!item.get("scope").isTextual() || !Set.of("SOURCE_RECORD","OBSERVATION","ARTEFACT","INSCRIPTION").contains(item.path("scope").asText()))) throw new IllegalArgumentException("Unapproved assertion scope");
        }
    }
}
