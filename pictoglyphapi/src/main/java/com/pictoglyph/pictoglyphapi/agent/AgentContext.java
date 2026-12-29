package com.pictoglyph.pictoglyphapi.agent;

import lombok.Builder;
import java.util.List;

@Builder
public record AgentContext(Long symbolId, Long languageId, Long placeId, String question, List<ArchiveKey> sources) {
    public AgentContext {
        sources = sources == null ? List.of() : List.copyOf(sources);
    }

    public AgentContext(Long symbolId, Long languageId, Long placeId, String question) {
        this(symbolId, languageId, placeId, question, List.of());
    }
}
