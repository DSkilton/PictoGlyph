package com.pictoglyph.pictoglyphapi.ml.language;

import com.fasterxml.jackson.databind.JsonNode;
import com.pictoglyph.pictoglyphapi.entities.core.Prediction;

import java.time.Instant;

public record PredictionView(Long id, Long symbolId, Long predictedLanguageId, Double score, Long modelVersionId,
                             String modelVersion, Instant createdAt, JsonNode details) {

    static PredictionView from(Prediction row) {
        return new PredictionView(row.getId(), row.getSymbol().getId(), row.getLanguage().getId(), row.getScore(),
                row.getModelVersion().getId(), row.getModelVersion().getVersion(), row.getCreatedAt(), row.getDetails());
    }
}
