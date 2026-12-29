package com.pictoglyph.pictoglyphapi.ingestion.api;

import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.ObjectReader;
import com.pictoglyph.pictoglyphapi.ingestion.llm.GptMappingFallbackService;
import com.pictoglyph.pictoglyphapi.ingestion.mapping.SourceFieldDiscoveryService;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

import java.io.IOException;
import java.io.InputStream;
import java.util.List;
import java.util.Set;
import java.util.regex.Pattern;

@RestController
public class GptMappingReviewController {

	private static final int MAX_BYTES = 32 * 1024;
	private static final int MAX_ITEMS = 20;
	private static final int MAX_FIELDS = 64;
	private static final Pattern NAME = Pattern.compile("[\\p{L}\\p{N}_][\\p{L}\\p{N}_ -]{0,63}");

	private final SourceFieldDiscoveryService discovery;
	private final GptMappingFallbackService service;
	private final ObjectReader reader;
	private final boolean enabled;

	public GptMappingReviewController(SourceFieldDiscoveryService discovery, GptMappingFallbackService service, ObjectMapper mapper,
			@Value("${pictoglyph.openai.mapping-review.enabled:false}") boolean enabled) {
		this.discovery = discovery;
		this.service = service;
		this.reader = mapper.readerFor(Request.class).with(JsonParser.Feature.STRICT_DUPLICATE_DETECTION)
				.with(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES, DeserializationFeature.FAIL_ON_TRAILING_TOKENS);
		this.enabled = enabled;
	}

	@PostMapping(value = "/ingestion/mappings/propose/gpt", consumes = MediaType.APPLICATION_JSON_VALUE)
	public GptMappingFallbackService.Review propose(InputStream body) throws IOException {
		if (!enabled || !service.reviewAvailable()) {
			throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE, "GPT mapping review is unavailable");
		}

		byte[] bytes = body.readNBytes(MAX_BYTES + 1);
		if (bytes.length > MAX_BYTES) {
			throw new ResponseStatusException(HttpStatus.PAYLOAD_TOO_LARGE, "Mapping sample exceeds 32 KiB");
		}

		Request request = parse(bytes);
		Set<String> fields = discovery.discoverFields(request.sampleItems());
		if (fields.isEmpty() || fields.size() > MAX_FIELDS) {
			throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Expected 1 to 64 scalar fields");
		}

		try {
			return service.review(request.sourceName(), fields, request.sampleItems());
		} catch (IllegalStateException failure) {
			throw new ResponseStatusException(HttpStatus.BAD_GATEWAY, "Mapping advisor failed");
		}
	}

	private record Request(String sourceName, List<JsonNode> sampleItems) { }

	private Request parse(byte[] bytes) {
		Request request;
		try {
			request = reader.readValue(bytes);
		} catch (IOException malformed) {
			throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Invalid mapping sample");
		}
		if (request == null || request.sourceName() == null || !NAME.matcher(request.sourceName()).matches()
				|| request.sampleItems() == null || request.sampleItems().isEmpty() || request.sampleItems().size() > MAX_ITEMS
				|| request.sampleItems().stream().anyMatch(item -> !validObject(item, 0))) {
			throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Expected a source name and 1 to 20 sample objects");
		}
		return request;
	}

	private boolean validObject(JsonNode item, int depth) {
		if (item == null || !item.isObject() || depth > 3) {
			return false;
		}
		for (var entry : item.properties()) {
			JsonNode value = entry.getValue();
			if (!NAME.matcher(entry.getKey()).matches() || value.isArray() || (value.isObject() && !validObject(value, depth + 1))) {
				return false;
			}
		}
		return true;
	}
}
