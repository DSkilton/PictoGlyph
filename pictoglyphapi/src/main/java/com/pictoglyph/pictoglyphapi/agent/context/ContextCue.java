package com.pictoglyph.pictoglyphapi.agent.context;

import com.fasterxml.jackson.databind.JsonNode;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.regex.Pattern;

record ContextCue(ContextType type, String description, double confidence) {
    private static final Pattern OBJECT_LABEL = Pattern.compile("(funerary|royal|administrative|trade|domestic|literary|legal|educational) (inscription|text|tablet|record|document|seal|object)\\.?", Pattern.CASE_INSENSITIVE);

    static List<ContextCue> read(JsonNode metadata) {
        if (metadata == null || !metadata.isObject()) return List.of();
        List<ContextCue> cues = new ArrayList<>();
        for (String field : List.of("context", "contextType", "context_type", "usage", "function")) {
            JsonNode value = metadata.path(field);
            if (value.isArray()) value.forEach(item -> readLabel(cues, field, item));
            else readLabel(cues, field, value);
        }
        for (String field : List.of("title", "description", "object_type", "objectName")) {
            JsonNode value = metadata.path(field);
            if (!usable(value)) continue;
            var label = OBJECT_LABEL.matcher(value.asText().strip());
            if (label.matches()) {
                var type = ContextType.valueOf(label.group(1).toUpperCase(Locale.ROOT));
                cues.add(new ContextCue(type, "Source " + field + " gives the object label “" + label.group() + "”.", 0.50));
            }
        }
        JsonNode culture = metadata.path("culture");
        if (usable(culture)) cues.add(new ContextCue(ContextType.CULTURAL, "Source culture field records “" + culture.asText().strip() + "”.", 0.70));
        return cues;
    }

    private static void readLabel(List<ContextCue> cues, String field, JsonNode value) {
        if (!usable(value)) return;
        for (ContextType type : ContextType.values()) {
            if (type.name().equalsIgnoreCase(value.asText().strip())) {
                cues.add(new ContextCue(type, "Source " + field + " explicitly lists " + type.name().toLowerCase(Locale.ROOT) + " use.", 0.70));
            }
        }
    }

    private static boolean usable(JsonNode value) {
        return value.isTextual() && value.asText().length() <= 400 && ContextSource.recorded(value.asText());
    }
}
