package com.pictoglyph.pictoglyphapi.agent.ml;

public record SymbolSimilarityMatch(Long symbolId, Double similarity, Long embeddingId) {
    public SymbolSimilarityMatch(Long symbolId, Double similarity) {
        this(symbolId, similarity, null);
    }
}
