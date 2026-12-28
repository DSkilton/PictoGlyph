package com.pictoglyph.collaboration.research;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import jakarta.servlet.http.HttpServletRequest;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.CacheControl;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.time.Duration;

@RestController
@RequestMapping("/api/catalogue")
public class ResearchController {
    static final int MAX_REPORT = 1024 * 1024;
    static final int MAX_CROP = 220 * 1024;
    private static final URI RECOGNISER = URI.create("http://recogniser:8091/");
    private final ObjectMapper mapper;
    private final Path report;
    private final boolean enabled;
    private final HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(2)).build();

    public ResearchController(ObjectMapper mapper, @Value("${COLLAB_FINDINGS_FILE:}") String file,
                              @Value("${COLLAB_RECOGNITION_ENABLED:false}") boolean enabled) {
        this.mapper = mapper;
        this.report = file.isBlank() ? null : Path.of(file);
        this.enabled = enabled;
    }

    @GetMapping("/findings")
    public ResponseEntity<JsonNode> findings() {
        if (report == null) return empty();
        if (!Files.isRegularFile(report, LinkOption.NOFOLLOW_LINKS)) throw unavailable();
        try (var input = Files.newInputStream(report, LinkOption.NOFOLLOW_LINKS)) {
            byte[] bytes = input.readNBytes(MAX_REPORT + 1);
            if (bytes.length > MAX_REPORT) throw unavailable();
            JsonNode data = mapper.readTree(bytes);
            if (data == null || !data.isObject() || data.path("schemaVersion").asInt() != 1
                    || !data.path("studyReport").isObject() || !data.path("studies").isArray()
                    || !data.path("kuRoSummary").isObject() || !data.path("kuRoCases").isArray()) throw unavailable();
            return json(data);
        } catch (IOException e) {
            throw unavailable();
        }
    }

    @GetMapping("/recogniser")
    public ResponseEntity<JsonNode> model() {
        return enabled ? forward(HttpRequest.newBuilder(RECOGNISER.resolve("model")).GET()) : empty();
    }

    @PostMapping(value = "/recognise", consumes = MediaType.IMAGE_JPEG_VALUE)
    public ResponseEntity<JsonNode> recognise(HttpServletRequest request) throws IOException {
        if (!enabled) throw unavailable();
        if (request.getContentLengthLong() > MAX_CROP) throw new ResponseStatusException(HttpStatus.PAYLOAD_TOO_LARGE);
        byte[] crop = request.getInputStream().readNBytes(MAX_CROP + 1);
        if (crop.length > MAX_CROP) throw new ResponseStatusException(HttpStatus.PAYLOAD_TOO_LARGE);
        if (crop.length < 4 || crop[0] != (byte)0xff || crop[1] != (byte)0xd8) throw new ResponseStatusException(HttpStatus.BAD_REQUEST);
        return forward(HttpRequest.newBuilder(RECOGNISER.resolve("predict")).header("Content-Type", MediaType.IMAGE_JPEG_VALUE)
                .POST(HttpRequest.BodyPublishers.ofByteArray(crop)));
    }

    private ResponseEntity<JsonNode> forward(HttpRequest.Builder request) {
        try {
            var response = client.send(request.timeout(Duration.ofSeconds(12)).build(), HttpResponse.BodyHandlers.ofByteArray());
            if (response.statusCode() == 422 || response.statusCode() == 400) throw new ResponseStatusException(HttpStatus.UNPROCESSABLE_ENTITY);
            if (response.statusCode() != 200 || response.body().length > 16384) throw unavailable();
            JsonNode data = mapper.readTree(response.body());
            if (data == null || !data.isObject()) throw unavailable();
            return json(data);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw unavailable();
        } catch (IOException e) {
            throw unavailable();
        }
    }

    private ResponseEntity<JsonNode> json(JsonNode node) {
        return ResponseEntity.ok().cacheControl(CacheControl.noStore()).body(node);
    }

    private ResponseEntity<JsonNode> empty() {
        return ResponseEntity.noContent().cacheControl(CacheControl.noStore()).build();
    }

    private ResponseStatusException unavailable() {
        return new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE);
    }
}
