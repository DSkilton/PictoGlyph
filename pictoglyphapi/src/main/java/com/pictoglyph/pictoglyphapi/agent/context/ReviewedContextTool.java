package com.pictoglyph.pictoglyphapi.agent.context;

import com.pictoglyph.pictoglyphapi.agent.AgentContext;
import com.pictoglyph.pictoglyphapi.agent.AgentTool;
import com.pictoglyph.pictoglyphapi.agent.Evidence;
import com.pictoglyph.pictoglyphapi.agent.tools.LanguageCandidateTool;
import com.pictoglyph.pictoglyphapi.entities.enums.ReviewStatus;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;

@Component
@RequiredArgsConstructor
public class ReviewedContextTool implements AgentTool, LanguageCandidateTool.CandidateContext {
    private static final Set<ContextType> USES = Set.of(ContextType.FUNERARY, ContextType.ADMINISTRATIVE,
            ContextType.TRADE, ContextType.DOMESTIC, ContextType.LITERARY, ContextType.LEGAL,
            ContextType.EDUCATIONAL, ContextType.ROYAL);
    private final MetadataEnrichmentTool enrichment;

    public String getName() {
        return "Reviewed context";
    }

    private List<ContextSuggestion> approved(ContextTarget target, long id) {
        return enrichment.approved(target, id).stream().filter(s -> s.targetType() == target && s.targetId() == id
                && s.status() == ReviewStatus.APPROVED).toList();
    }

    public List<Evidence> execute(AgentContext context) {
        var result = new ArrayList<Evidence>();
        if (context.symbolId() != null) add(result, ContextTarget.SYMBOL, context.symbolId());
        if (context.languageId() != null) add(result, ContextTarget.LANGUAGE, context.languageId());
        if (context.placeId() != null) add(result, ContextTarget.PLACE, context.placeId());
        return result;
    }

    private void add(List<Evidence> result, ContextTarget target, long id) {
        for (var row : approved(target, id)) {
            result.add(new Evidence(getName(), row.suggestedContext() + " · " + row.description(),
                    row.confidence(), List.of("context_evidence:" + row.id()), null, false));
        }
    }

    public List<Evidence> evaluate(long symbolId, long languageId) {
        var contexts = approved(ContextTarget.SYMBOL, symbolId);
        if (contexts.isEmpty()) return List.of();
        var candidates = approved(ContextTarget.LANGUAGE, languageId);
        var result = new ArrayList<Evidence>();
        for (var source : contexts) {
            if (!USES.contains(source.suggestedContext())) continue;
            for (var candidate : candidates) {
                if (candidate.suggestedContext() != source.suggestedContext()
                        || candidate.evidenceSource().equalsIgnoreCase(source.evidenceSource())) continue;
                result.add(new Evidence(getName(), "Shared recorded use · " + source.suggestedContext(),
                        Math.min(source.confidence(), candidate.confidence()),
                        List.of("context_evidence:" + source.id(), "context_evidence:" + candidate.id()), languageId, false));
            }
        }
        return result;
    }
}
