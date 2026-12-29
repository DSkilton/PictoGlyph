package com.pictoglyph.pictoglyphapi.ingestion.llm;

import java.util.List;
import java.util.Set;

public interface GptMappingAdvisor {

	record Advice(String model, String promptVersion, List<GptFieldSuggestion> suggestions, int rejected) { }

	boolean available();

	Advice assess(String sourceName, Set<String> discoveredFields);

	default List<GptFieldSuggestion> suggest(String sourceName, Set<String> discoveredFields) {
		return assess(sourceName, discoveredFields).suggestions();
	}
}
