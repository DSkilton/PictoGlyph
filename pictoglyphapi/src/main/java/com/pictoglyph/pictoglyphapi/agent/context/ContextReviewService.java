package com.pictoglyph.pictoglyphapi.agent.context;

import com.pictoglyph.pictoglyphapi.entities.enums.ReviewStatus;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.List;

@Service
@RequiredArgsConstructor
public class ContextReviewService {
    private final ContextEvidenceRepository repository;

    @Transactional
    public ContextSuggestion propose(ContextTarget targetType, long targetId, ContextType context, String description, double confidence, String source) {
        var proposal = new ContextEvidence(targetType, targetId, context, description, confidence, source);
        return repository.findByTargetTypeAndTargetIdAndSuggestedContextAndEvidenceSourceAndDescription(
                        targetType, targetId, context, proposal.getEvidenceSource(), proposal.getDescription())
                .orElseGet(() -> repository.save(proposal)).suggestion();
    }

    @Transactional(readOnly = true)
    public List<ContextSuggestion> pending(ContextTarget targetType, long targetId) {
        return repository.findByTargetTypeAndTargetIdAndStatusOrderByIdAsc(targetType, targetId, ReviewStatus.PENDING_REVIEW)
                .stream().map(ContextEvidence::suggestion).toList();
    }

    @Transactional
    public ContextSuggestion review(long id, ReviewStatus decision, String reviewer, String reason) {
        var evidence = repository.findById(id).orElseThrow(() -> new IllegalArgumentException("Context suggestion not found"));
        evidence.review(decision, reviewer, reason);
        return evidence.suggestion();
    }
}
