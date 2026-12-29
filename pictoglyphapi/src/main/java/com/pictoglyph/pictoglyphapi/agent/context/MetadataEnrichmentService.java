package com.pictoglyph.pictoglyphapi.agent.context;

import com.pictoglyph.pictoglyphapi.entities.enums.ReviewStatus;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.List;
import java.util.stream.Stream;

@Service
@RequiredArgsConstructor
class MetadataEnrichmentService implements MetadataEnrichmentTool {
    private final ContextSourceReader sources;
    private final ContextReviewService reviews;
    private final ContextEvidenceRepository repository;

    @Override
    @Transactional
    public List<ContextSuggestion> suggest(ContextTarget targetType, long targetId) {
        if (targetType == null || targetId <= 0) throw new IllegalArgumentException("A target and positive record ID are required");
        var source = sources.read(targetType, targetId).orElse(null);
        if (source == null || !ContextSource.recorded(source.reference())) return List.of();

        String citation = source.citation(targetType, targetId);
        return Stream.concat(ContextCue.read(source.metadata()).stream(), ContextCue.read(source.raw()).stream())
                .distinct()
                .map(cue -> reviews.propose(targetType, targetId, cue.type(), cue.description(), cue.confidence(), citation))
                .filter(ContextSuggestion::requiresHumanReview)
                .toList();
    }

    @Override
    @Transactional(readOnly = true)
    public List<ContextSuggestion> approved(ContextTarget targetType, long targetId) {
        return repository.findByTargetTypeAndTargetIdAndStatusOrderByIdAsc(targetType, targetId, ReviewStatus.APPROVED)
                .stream().map(ContextEvidence::suggestion).toList();
    }
}
