package com.pictoglyph.pictoglyphapi.agent.ml;

import com.fasterxml.jackson.databind.JsonNode;
import com.pictoglyph.pictoglyphapi.entities.ml.MlEmbedding;
import com.pictoglyph.pictoglyphapi.repositories.ml.MlEmbeddingRepository;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.web.client.RestTemplateBuilder;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestTemplate;

import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.Objects;

@Component
public class HttpSymbolSimilarityClient implements SymbolSimilarityClient {
    private final RestTemplate http;
    private final String baseUrl;
    private final MlEmbeddingRepository embeddings;

    public HttpSymbolSimilarityClient(RestTemplateBuilder builder, @Value("${pictoglyph.ml.base-url}") String baseUrl,
                                      MlEmbeddingRepository embeddings) {
        this.http = builder.setConnectTimeout(Duration.ofSeconds(3)).setReadTimeout(Duration.ofSeconds(10)).build();
        this.baseUrl = baseUrl;
        this.embeddings = embeddings;
    }

    record Vector(Long symbolId, Long embeddingId, String symbolCode, String inputChecksum, String modelName,
                  String modelVersion, String modelProfile, int embeddingDimension, JsonNode preprocessing, JsonNode embedding) {
        static Vector from(MlEmbedding e) {
            return new Vector(e.getSymbolId(), e.getId(), "symbol-" + e.getSymbolId(), e.getInputChecksum(),
                    e.getModelName(), e.getModelVersion(), e.getModelProfile(), e.getEmbeddingDimension(),
                    e.getPreprocessing(), e.getEmbedding());
        }
    }

    @Override
    public SymbolSimilarityResponse findSimilarSymbols(Long symbolId) {
        var query = embeddings.findFirstBySymbolIdAndModelProfileOrderByIdDesc(symbolId, "SIGLIP_BASELINE_V1");
        if (query.isEmpty()) return null;
        var q = query.get();
        var candidates = embeddings.findTop2000ByModelProfileAndModelVersionAndSymbolIdNotOrderByIdDesc(
                q.getModelProfile(), q.getModelVersion(), symbolId).stream()
                .filter(e -> Objects.equals(e.getPreprocessing(), q.getPreprocessing())
                        && e.getEmbeddingDimension() == q.getEmbeddingDimension())
                .map(Vector::from).toList();
        if (candidates.isEmpty()) return new SymbolSimilarityResponse(symbolId, q.getModelName(), List.of());
        var result = http.postForObject(baseUrl + "/symbols/{id}/similar",
                Map.of("query", Vector.from(q), "candidates", candidates), SymbolSimilarityResponse.class, symbolId);
        if (result == null || !symbolId.equals(result.querySymbolId()) || !q.getId().equals(result.queryEmbeddingId())
                || result.matches() == null || result.matches().size() > 10) return null;
        for (var match : result.matches()) {
            if (match == null || match.similarity() == null || !Double.isFinite(match.similarity())
                    || Math.abs(match.similarity()) > 1 || candidates.stream().noneMatch(candidate ->
                    candidate.symbolId().equals(match.symbolId()) && candidate.embeddingId().equals(match.embeddingId()))) return null;
        }
        return result;
    }
}
