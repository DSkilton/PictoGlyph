package com.pictoglyph.pictoglyphapi.agent.context;

import com.pictoglyph.pictoglyphapi.entities.enums.ReviewStatus;

public record ContextSuggestion(long id, ContextTarget targetType, long targetId, ContextType suggestedContext,
        String description, double confidence, String evidenceSource, ReviewStatus status) {
    public boolean requiresHumanReview() {
        return status == ReviewStatus.PENDING_REVIEW;
    }
}
