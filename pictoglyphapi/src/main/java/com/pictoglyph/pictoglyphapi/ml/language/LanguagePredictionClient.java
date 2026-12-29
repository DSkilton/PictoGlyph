package com.pictoglyph.pictoglyphapi.ml.language;

import com.fasterxml.jackson.annotation.JsonProperty;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.web.client.RestTemplateBuilder;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Component;
import org.springframework.web.client.HttpStatusCodeException;
import org.springframework.web.client.ResourceAccessException;
import org.springframework.web.client.RestClientException;
import org.springframework.web.client.RestTemplate;
import org.springframework.web.server.ResponseStatusException;

import java.net.SocketTimeoutException;
import java.time.Duration;
import java.util.HashSet;
import java.util.List;

@Component
public class LanguagePredictionClient {
    static final int TOP_K = 3;
    private final RestTemplate http;
    private final String endpoint;

    public LanguagePredictionClient(RestTemplateBuilder builder, @Value("${pictoglyph.ml.base-url}") String baseUrl,
                                    @Value("${pictoglyph.ml.prediction-timeout:10s}") Duration timeout) {
        http = builder.setConnectTimeout(Duration.ofSeconds(3)).setReadTimeout(timeout).build();
        endpoint = baseUrl.replaceFirst("/+$", "") + "/predict/language";
    }

    record Query(@JsonProperty("symbol_id") long symbolId, @JsonProperty("image_path") String imagePath,
                 @JsonProperty("top_k") int topK) {}

    public record Candidate(@JsonProperty("language_id") Long languageId, Double score, Double distance,
                            @JsonProperty("symbol_ids") List<Long> symbolIds) {}

    public record Ranking(@JsonProperty("model_version_id") Long versionId,
                          @JsonProperty("model_version") String version, List<Candidate> candidates) {}

    public Ranking predict(long symbolId, String imagePath) {
        if (symbolId <= 0 || imagePath == null || imagePath.isBlank()) {
            throw new ResponseStatusException(HttpStatus.UNPROCESSABLE_ENTITY, "Missing symbol or image");
        }
        try {
            var response = http.postForEntity(endpoint, new Query(symbolId, imagePath, TOP_K), Ranking.class);
            if (response.getStatusCode() != HttpStatus.OK || !valid(response.getBody(), symbolId)) {
                throw invalidResponse();
            }
            return response.getBody();
        } catch (HttpStatusCodeException e) {
            throw switch (e.getStatusCode().value()) {
                case 404, 422 -> new ResponseStatusException(HttpStatus.UNPROCESSABLE_ENTITY, "Image unavailable or invalid");
                case 409 -> new ResponseStatusException(HttpStatus.CONFLICT, "No eligible neighbours");
                case 503 -> new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE, "Language model unavailable");
                default -> invalidResponse();
            };
        } catch (ResourceAccessException e) {
            HttpStatus status = e.getMostSpecificCause() instanceof SocketTimeoutException
                    ? HttpStatus.GATEWAY_TIMEOUT : HttpStatus.SERVICE_UNAVAILABLE;
            throw new ResponseStatusException(status, "Language service unavailable");
        } catch (RestClientException e) {
            throw invalidResponse();
        }
    }

    static ResponseStatusException invalidResponse() {
        return new ResponseStatusException(HttpStatus.BAD_GATEWAY, "Invalid language service response");
    }

    private static boolean valid(Ranking ranking, long symbolId) {
        if (ranking == null || ranking.versionId() == null || ranking.versionId() <= 0
                || ranking.version() == null || ranking.version().isBlank() || ranking.candidates() == null
                || ranking.candidates().isEmpty() || ranking.candidates().size() > TOP_K) return false;
        var languages = new HashSet<Long>();
        var neighbours = new HashSet<Long>();
        double previous = 1;
        double total = 0;
        for (Candidate c : ranking.candidates()) {
            if (c == null || c.languageId() == null || c.languageId() <= 0 || !languages.add(c.languageId())
                    || !unit(c.score()) || !unit(c.distance()) || c.score() > previous
                    || c.symbolIds() == null || c.symbolIds().isEmpty()) return false;
            for (Long id : c.symbolIds()) {
                if (id == null || id <= 0 || id == symbolId || !neighbours.add(id)) return false;
            }
            previous = c.score();
            total += previous;
        }
        return total > 0 && total <= 1 + 1e-6;
    }

    private static boolean unit(Double value) {
        return value != null && value >= 0 && value <= 1;
    }
}
