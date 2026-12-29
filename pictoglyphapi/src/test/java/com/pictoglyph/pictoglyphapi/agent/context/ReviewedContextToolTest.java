package com.pictoglyph.pictoglyphapi.agent.context;

import com.pictoglyph.pictoglyphapi.agent.AgentContext;
import com.pictoglyph.pictoglyphapi.entities.enums.ReviewStatus;
import org.junit.jupiter.api.Test;

import java.util.List;

import static com.pictoglyph.pictoglyphapi.agent.context.ContextTarget.*;
import static com.pictoglyph.pictoglyphapi.agent.context.ContextType.*;
import static com.pictoglyph.pictoglyphapi.entities.enums.ReviewStatus.*;
import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.*;

class ReviewedContextToolTest {
    private final MetadataEnrichmentTool service = mock(MetadataEnrichmentTool.class);
    private final ReviewedContextTool tool = new ReviewedContextTool(service);

    private ContextSuggestion cue(long id, ContextTarget subject, ContextType type, String ref, ReviewStatus status) {
        return new ContextSuggestion(id, subject, 1, type, "Source description", 0.7, ref, status);
    }

    @Test
    void onlyApprovedSpecificUsesFromDistinctCitationsSupportACandidate() {
        when(service.approved(SYMBOL, 1)).thenReturn(List.of(cue(1, SYMBOL, TRADE, "A", APPROVED),
                cue(2, SYMBOL, CULTURAL, "B", APPROVED), cue(3, SYMBOL, RELIGIOUS, "C", APPROVED)));
        when(service.approved(LANGUAGE, 1)).thenReturn(List.of(cue(4, LANGUAGE, TRADE, "A", APPROVED),
                cue(5, LANGUAGE, TRADE, "D", PENDING_REVIEW), cue(6, LANGUAGE, TRADE, "D", REJECTED),
                cue(7, LANGUAGE, TRADE, "D", APPROVED), cue(8, LANGUAGE, CULTURAL, "D", APPROVED),
                cue(9, LANGUAGE, RELIGIOUS, "D", APPROVED)));
        var support = tool.evaluate(1, 1);
        assertThat(support).hasSize(1);
        assertThat(support.getFirst().records()).containsExactly("context_evidence:1", "context_evidence:7");
        assertThat(tool.execute(AgentContext.builder().languageId(1L).build())).hasSize(4)
                .allMatch(reason -> reason.candidateLanguageId() == null);
        verify(service, never()).suggest(any(), anyLong());
    }
}
