package com.pictoglyph.pictoglyphapi.observation;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.*;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClientException;
import org.springframework.web.client.RestTemplate;
import org.springframework.web.server.ResponseStatusException;
import java.util.Base64;
import java.util.Map;

@Component
public class ObservationEmbeddingClient {
    private final RestTemplate client;
    private final String token;
    private final String base;

    public ObservationEmbeddingClient(@Value("${pictoglyph.research-import.token:}") String token, @Value("${pictoglyph.observations.ml-port:8001}") int port) {
        if (port < 1 || port > 65535) throw new IllegalArgumentException("Invalid ML port");
        this.token = token;
        this.base = "http://127.0.0.1:" + port + "/observations/embedding";
        var factory = new SimpleClientHttpRequestFactory();
        factory.setConnectTimeout(5000);
        factory.setReadTimeout(180000);
        client = new RestTemplate(factory);
    }

    public ObservationEmbeddingContract.Profile profile() {
        return exchange(base + "/profile", HttpMethod.GET, null, ObservationEmbeddingContract.Profile.class);
    }

    public ObservationEmbeddingContract.Encoded encode(String checksum, byte[] png) {
        return exchange(base, HttpMethod.POST, Map.of("cropSha256", checksum, "pngBase64", Base64.getEncoder().encodeToString(png)), ObservationEmbeddingContract.Encoded.class);
    }

    private <T> T exchange(String url, HttpMethod method, Object body, Class<T> type) {
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);
        headers.set("X-PictoGlyph-Import-Token", token);
        try {
            T response = client.exchange(url, method, new HttpEntity<>(body, headers), type).getBody();
            if (response == null) throw new ResponseStatusException(HttpStatus.BAD_GATEWAY, "Empty ML response");
            return response;
        } catch (RestClientException error) {
            throw new ResponseStatusException(HttpStatus.BAD_GATEWAY, "Observation ML service failed; check local ML service logs", error);
        }
    }
}
