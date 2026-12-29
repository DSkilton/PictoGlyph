package com.pictoglyph.pictoglyphapi.ml.language;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.springframework.boot.web.client.RestTemplateBuilder;
import org.springframework.http.HttpMethod;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.web.server.ResponseStatusException;

import java.net.ConnectException;
import java.net.SocketTimeoutException;
import java.time.Duration;

import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.*;
import static org.springframework.test.web.client.response.MockRestResponseCreators.*;

class LanguagePredictionClientTest {
    private static final String URL = "http://localhost:8001/predict/language";
    private static final String VALID = """
            {"model_version_id":8,"model_version":"v1","candidates":[
             {"language_id":4,"score":0.7,"distance":0.12,"symbol_ids":[8,9]},
             {"language_id":5,"score":0.3,"distance":0.18,"symbol_ids":[10]}]}
            """;
    private MockRestServiceServer server;
    private LanguagePredictionClient client;

    @BeforeEach
    void setUp() {
        var builder = new RestTemplateBuilder().additionalCustomizers(http -> server = MockRestServiceServer.createServer(http));
        client = new LanguagePredictionClient(builder, "http://localhost:8001/", Duration.ofSeconds(4));
    }

    @Test
    void transmitsOnlyIdPathAndLimit() {
        server.expect(requestTo(URL)).andExpect(method(HttpMethod.POST))
                .andExpect(content().json("""
                    {"symbol_id":1,"image_path":"a.png","top_k":3}
                    """, true)).andRespond(withSuccess(VALID, MediaType.APPLICATION_JSON));
        var ranking = client.predict(1, "a.png");
        assertThat(ranking.versionId()).isEqualTo(8);
        assertThat(ranking.version()).isEqualTo("v1");
        assertThat(ranking.candidates().getFirst().symbolIds()).containsExactly(8L, 9L);
        server.verify();
    }

    @ParameterizedTest
    @CsvSource({"404,422", "422,422", "409,409", "500,502", "503,503", "204,502"})
    void handlesUpstreamErrors(int upstream, int expected) {
        server.expect(requestTo(URL)).andRespond(withStatus(HttpStatus.valueOf(upstream)));
        assertFailure(expected, "a.png");
    }

    @Test
    void handlesConnectionFailureAndTimeout() {
        server.expect(requestTo(URL)).andRespond(withException(new ConnectException()));
        server.expect(requestTo(URL)).andRespond(withException(new SocketTimeoutException()));
        assertFailure(503, "a.png");
        assertFailure(504, "a.png");
    }

    @Test
    void rejectsMalformedUnsortedSelfMatchingOrDuplicateEvidence() {
        assertFailure(422, " ");
        for (String json : new String[]{"{}", "{", VALID.replace("0.7", "-0.1"),
                VALID.replace("0.7", "0.1"), VALID.replace("0.3", "0.6"),
                VALID.replace("[10]", "[8]"), VALID.replace("[10]", "[1]"), VALID.replace("[10]", "[]")}) {
            server.reset();
            server.expect(requestTo(URL)).andRespond(withSuccess(json, MediaType.APPLICATION_JSON));
            assertFailure(502, "a.png");
        }
    }

    private void assertFailure(int status, String path) {
        var ex = assertThrows(ResponseStatusException.class, () -> client.predict(1, path));
        assertThat(ex.getStatusCode().value()).isEqualTo(status);
    }
}
