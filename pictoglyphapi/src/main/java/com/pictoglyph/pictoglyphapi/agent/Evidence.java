package com.pictoglyph.pictoglyphapi.agent;

import lombok.Builder;

import java.util.List;

@Builder
public record Evidence(String source, String description, double confidence, List<String> records,
                       Long candidateLanguageId, boolean contradicts) {
    public Evidence {
        records = records == null ? List.of() : List.copyOf(records);
        if (!Double.isFinite(confidence) || confidence < 0 || confidence > 1) {
            throw new IllegalArgumentException("Evidence confidence must be in [0,1]");
        }
        if (candidateLanguageId != null && (candidateLanguageId <= 0 || records.isEmpty())) {
            throw new IllegalArgumentException("Candidate evidence must reference a source record");
        }
    }

    public Evidence(String source, String description, double confidence) {
        this(source, description, confidence, List.of(), null, false);
    }
}
