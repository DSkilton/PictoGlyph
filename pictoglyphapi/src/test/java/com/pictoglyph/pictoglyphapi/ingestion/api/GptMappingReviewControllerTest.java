package com.pictoglyph.pictoglyphapi.ingestion.api;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.pictoglyph.pictoglyphapi.ingestion.llm.GptMappingFallbackService;
import com.pictoglyph.pictoglyphapi.ingestion.llm.OpenAiGptMappingAdvisor;
import com.pictoglyph.pictoglyphapi.ingestion.llm.OpenAiResponseClient;
import com.pictoglyph.pictoglyphapi.ingestion.mapping.SourceFieldDiscoveryService;
import com.pictoglyph.pictoglyphapi.ingestion.mapping.SourceFieldMatcher;
import com.pictoglyph.pictoglyphapi.ingestion.mapping.SourceFieldValueReader;
import com.pictoglyph.pictoglyphapi.ingestion.mapping.SourceMappingTarget;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.mock.http.client.MockClientHttpRequest;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import org.springframework.web.client.RestTemplate;

import java.util.List;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.requestTo;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withStatus;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withSuccess;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

class GptMappingReviewControllerTest {

	private static final String PATH = "/ingestion/mappings/propose/gpt";
	private static final String RESPONSES = "https://api.openai.com/v1/responses";
	private static final String SAMPLE = """
			{"sourceName":"PrivateCollection","sampleItems":[
			    {"accession_number":"EA123","metadata":{"display_name":"Private object"},"image_url":"https://example.test/private.jpg"}
			]}
			""";

	private final ObjectMapper mapper = new ObjectMapper();
	private final RestTemplate client = new RestTemplate();
	private final MockRestServiceServer server = MockRestServiceServer.createServer(client);
	private final SourceFieldDiscoveryService discovery = new SourceFieldDiscoveryService();

	private MockMvc endpoint(boolean enabled, boolean openAi, String key) {
		var responses = new OpenAiResponseClient(client, key, "fixture-model", openAi);
		var advisor = new OpenAiGptMappingAdvisor(responses, mapper);
		var fallback = new GptMappingFallbackService(advisor, new SourceFieldValueReader(), false);
		return MockMvcBuilders.standaloneSetup(new GptMappingReviewController(discovery, fallback, mapper, enabled)).build();
	}

	private String response(String text) {
		var response = mapper.createObjectNode().put("status", "completed");
		response.putArray("output").addObject().putArray("content").addObject().put("type", "output_text").put("text", text);
		return response.toString();
	}

	@Test
	void onlyFieldNamesLeaveTheServerAndApprovalCannotComeFromTheModel() throws Exception {
		server.expect(requestTo(RESPONSES)).andExpect(request -> {
			String body = ((MockClientHttpRequest) request).getBodyAsString();
			assertThat(body).contains("metadata.display_name", "image_url", "accession_number")
					.doesNotContain("PrivateCollection", "Private object", "EA123", "example.test", "fixture-key");
			assertThat(mapper.readTree(body).path("store").asBoolean()).isFalse();
		}).andRespond(withSuccess(response("""
				{"status":"APPROVED","suggestions":[
				    {"target":"SYMBOL_CODE","sourceField":"accession_number","reason":"Looks like a sign"},
				    {"target":"IMAGE_PATH","sourceField":"image_url","reason":"Image field"},
				    {"target":"TITLE","sourceField":"metadata.display_name","reason":"Name field"},
				    {"target":"PLACE","sourceField":"invented","reason":"Missing"}
				]}
				"""), MediaType.APPLICATION_JSON));

		String body = endpoint(true, true, "fixture-key").perform(post(PATH).contentType(MediaType.APPLICATION_JSON).content(SAMPLE))
				.andExpect(status().isOk()).andReturn().getResponse().getContentAsString();
		server.verify();
		assertThat(body).doesNotContain("EA123", "Private object", "private.jpg", "fixture-key", "invented", "accession_number", "APPROVED");
		JsonNode result = mapper.readTree(body);
		assertThat(result.path("sourceName").asText()).isEqualTo("PrivateCollection");
		assertThat(result.path("status").asText()).isEqualTo("PENDING_REVIEW");
		assertThat(result.path("model").asText()).isEqualTo("fixture-model");
		assertThat(result.path("promptVersion").asText()).isEqualTo("mapping-fields-v1");
		assertThat(result.path("sampledItemCount").asInt()).isEqualTo(1);
		assertThat(result.path("discoveredFieldCount").asInt()).isEqualTo(3);
		assertThat(result.path("accepted").asInt()).isEqualTo(2);
		assertThat(result.path("rejected").asInt()).isEqualTo(2);

		List<JsonNode> items = List.of(mapper.readTree(SAMPLE).path("sampleItems").get(0));
		var matches = new SourceFieldMatcher().matchFields(discovery.discoverFields(items), items);
		assertThat(result.path("candidates").size()).isEqualTo(2);
		for (JsonNode candidate : result.path("candidates")) {
			SourceMappingTarget target = SourceMappingTarget.valueOf(candidate.path("target").asText());
			assertThat(candidate.path("sourceField").asText()).isEqualTo(matches.get(target).sourceField());
			assertThat(candidate.path("reason").asText()).contains("sample coverage 1/1");
		}
	}

	@Test
	void unavailableConfigurationsCannotSendRequests() throws Exception {
		for (MockMvc mvc : List.of(endpoint(false, true, "fixture-key"), endpoint(true, false, "fixture-key"), endpoint(true, true, " "))) {
			mvc.perform(post(PATH).contentType(MediaType.APPLICATION_JSON).content(SAMPLE)).andExpect(status().isServiceUnavailable());
		}
		server.verify();
	}

	@Test
	void rejectsUrlsApprovalFieldsAndInvalidSamplesBeforeCallingTheAdvisor() throws Exception {
		MockMvc mvc = endpoint(true, true, "fixture-key");
		for (String invalid : List.of(
				"{\"sourceName\":\"Museum\",\"apiUrl\":\"https://example.test\"}",
				SAMPLE.replace("PrivateCollection\"", "PrivateCollection\",\"status\":\"APPROVED\""),
				SAMPLE.replace("image_url", "nested.path"),
				SAMPLE.replace("image_url", "accession_number"),
				"{\"sourceName\":\"Museum\",\"sampleItems\":[]}",
				"{\"sourceName\":\"Museum\",\"sampleItems\":[{}]}",
				"{\"sourceName\":\"Museum\",\"sampleItems\":[null]}",
				"{\"sourceName\":\"Museum\",\"sampleItems\":[" + "{\"field\":0},".repeat(20) + "{}]}",
				SAMPLE + "{}")) {
			mvc.perform(post(PATH).contentType(MediaType.APPLICATION_JSON).content(invalid)).andExpect(status().isBadRequest());
		}
		mvc.perform(post(PATH).contentType(MediaType.APPLICATION_JSON).content("x".repeat(32 * 1024 + 1)))
				.andExpect(status().isPayloadTooLarge());
		server.verify();
	}

	@Test
	void noPrivateProviderFailureIsReturned() throws Exception {
		server.expect(requestTo(RESPONSES)).andRespond(withStatus(HttpStatus.UNAUTHORIZED).body("PRIVATE_ERROR"));
		var result = endpoint(true, true, "fixture-key").perform(post(PATH).contentType(MediaType.APPLICATION_JSON).content(SAMPLE))
				.andExpect(status().isBadGateway()).andReturn().getResponse();
		assertThat(result.getErrorMessage()).isEqualTo("Mapping advisor failed");
		assertThat(result.getContentAsString()).doesNotContain("fixture-key", "PRIVATE_ERROR");
		server.verify();
	}
}
