package com.pictoglyph.pictoglyphapi.agent.context;

import java.util.List;

public interface MetadataEnrichmentTool {
    List<ContextSuggestion> suggest(ContextTarget targetType, long targetId);
    List<ContextSuggestion> approved(ContextTarget targetType, long targetId);
}
