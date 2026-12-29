package com.pictoglyph.pictoglyphapi.agent.context;

import com.fasterxml.jackson.databind.JsonNode;

import java.nio.charset.StandardCharsets;
import java.util.Locale;
import java.util.Set;

record ContextSource(String reference, JsonNode metadata, JsonNode raw) {
    private static final Set<String> MISSING = Set.of("", "unknown", "none", "null", "uncertain", "not recorded", "n/a", "-", "?");

    static boolean recorded(String value) {
        return value != null && !MISSING.contains(value.strip().toLowerCase(Locale.ROOT));
    }

    static boolean publishable(String value) {
        if (value.getBytes(StandardCharsets.UTF_8).length > 1000) return false;
        return !value.contains("://") || !(value.contains("@") || value.contains("?") || value.contains("#"));
    }

    String citation(ContextTarget targetType, long targetId) {
        return publishable(reference) ? reference.strip() : targetType + ":" + targetId;
    }
}
