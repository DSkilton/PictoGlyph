package com.pictoglyph.pictoglyphapi.observation;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.JsonNodeFactory;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

public final class SourceMetadataMapper {
    static final List<String> ARTEFACT_FIELDS = List.of("current_institution", "discovery_date", "material", "provenance_notes", "source_dataset");
    private static final Map<String, String> ANCIENT = Map.of("script", "script", "site", "site", "region", "region", "period", "period", "object_type", "object_type", "inscription_id", "source_inscription_id");
    private static final Map<String, String> MET = Map.ofEntries(Map.entry("medium", "material"), Map.entry("period", "period"), Map.entry("dynasty", "dynasty"), Map.entry("culture", "culture"), Map.entry("objectBeginDate", "date_from"), Map.entry("objectEndDate", "date_to"), Map.entry("objectDate", "source_date_text"), Map.entry("country", "source_country"), Map.entry("region", "source_region"), Map.entry("geographyType", "geography_type"), Map.entry("excavation", "excavation"), Map.entry("repository", "recording_institution"), Map.entry("title", "title"), Map.entry("objectName", "object_type"));
    private static final Set<String> ANCIENT_SOURCES = Set.of("cretan-hieroglyphic", "indus-lipi", "lineara-corpus");
    private static final Set<String> MISSING = Set.of("", "-", "?", "unknown", "n/a", "none", "null", "not recorded", "uncertain");

    public ArrayNode map(long recordId, String sourceId, JsonNode context, JsonNode raw) {
        ArrayNode result = JsonNodeFactory.instance.arrayNode();
        for (String field : ARTEFACT_FIELDS) {
            append(result, recordId, context, "archaeological_context", field, field);
        }
        if ("met-openaccess-metadata".equals(sourceId)) {
            append(result, recordId, raw, "raw_record", MET);
        } else if (ANCIENT_SOURCES.contains(sourceId)) {
            append(result, recordId, context, "archaeological_context", ANCIENT);
        }
        return result;
    }

    private void append(ArrayNode result, long id, JsonNode source, String column, Map<String, String> fields) {
        fields.entrySet().stream().sorted(Map.Entry.comparingByKey()).forEach(entry ->
                append(result, id, source, column, entry.getKey(), entry.getValue()));
    }

    private void append(ArrayNode result, long id, JsonNode source, String column, String key, String field) {
        if (source == null || !source.isObject()) return;
        JsonNode value = source.get(key);
        if (value == null || value.isNull() || value.isContainerNode() || MISSING.contains(value.asText().strip().toLowerCase(Locale.ROOT))) return;
        var assertion = result.addObject();
        assertion.put("field", field);
        assertion.set("value", value.deepCopy());
        assertion.put("status", "SOURCE_RECORDED");
        assertion.put("scope", "SOURCE_RECORD");
        assertion.put("evidence", "research_source_record:" + id + "/" + column + "/" + key);
    }
}
