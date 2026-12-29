package com.pictoglyph.pictoglyphapi.agent.context;

import com.pictoglyph.pictoglyphapi.entities.enums.ReviewStatus;
import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.EnumType;
import jakarta.persistence.Enumerated;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.GenerationType;
import jakarta.persistence.Id;
import jakarta.persistence.Table;
import jakarta.persistence.UniqueConstraint;
import jakarta.persistence.Version;
import lombok.AccessLevel;
import lombok.Getter;
import lombok.NoArgsConstructor;

import java.time.Instant;

@Entity
@Table(name = "context_evidence", uniqueConstraints = @UniqueConstraint(name = "uk_context_evidence_source",
        columnNames = {"target_type", "target_id", "suggested_context", "evidence_source", "description"}))
@Getter
@NoArgsConstructor(access = AccessLevel.PROTECTED)
class ContextEvidence {
    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Version
    private long version;

    @Enumerated(EnumType.STRING)
    @Column(name = "target_type", nullable = false, updatable = false)
    private ContextTarget targetType;

    @Column(name = "target_id", nullable = false, updatable = false)
    private long targetId;

    @Enumerated(EnumType.STRING)
    @Column(name = "suggested_context", nullable = false, updatable = false)
    private ContextType suggestedContext;

    @Column(nullable = false, updatable = false, length = 500)
    private String description;

    @Column(nullable = false, updatable = false)
    private double confidence;

    @Column(name = "evidence_source", nullable = false, updatable = false, length = 1000)
    private String evidenceSource;

    @Column(nullable = false, updatable = false)
    private Instant createdAt = Instant.now();

    @Enumerated(EnumType.STRING)
    @Column(nullable = false)
    private ReviewStatus status = ReviewStatus.PENDING_REVIEW;

    @Column(length = 200)
    private String reviewer;

    @Column(length = 2000)
    private String reviewReason;

    private Instant reviewedAt;

    ContextEvidence(ContextTarget targetType, long targetId, ContextType context, String description, double confidence, String source) {
        if (targetType == null || targetId <= 0 || context == null) {
            throw new IllegalArgumentException("A target, positive record ID and context are required");
        }
        if (!Double.isFinite(confidence) || confidence < 0 || confidence > 1) {
            throw new IllegalArgumentException("Confidence must be between zero and one");
        }
        if (!ContextSource.recorded(source) || !ContextSource.publishable(source)) {
            throw new IllegalArgumentException("Supply a recorded source citation or a public URL without credentials or query parameters");
        }
        this.targetType = targetType;
        this.targetId = targetId;
        this.suggestedContext = context;
        this.description = required(description, 500, "Reasoning");
        this.confidence = confidence;
        this.evidenceSource = required(source, 1000, "Source reference");
    }

    void review(ReviewStatus decision, String reviewer, String reason) {
        if (status != ReviewStatus.PENDING_REVIEW) throw new IllegalStateException("This suggestion has already been reviewed");
        if (decision != ReviewStatus.APPROVED && decision != ReviewStatus.REJECTED) {
            throw new IllegalArgumentException("Approve or reject the pending suggestion");
        }
        String name = required(reviewer, 200, "Reviewer");
        this.reviewReason = required(reason, 2000, "Review reason");
        this.reviewer = name;
        this.status = decision;
        this.reviewedAt = Instant.now();
    }

    ContextSuggestion suggestion() {
        return new ContextSuggestion(id, targetType, targetId, suggestedContext, description, confidence, evidenceSource, status);
    }

    private static String required(String value, int limit, String field) {
        if (value == null || value.isBlank() || value.length() > limit) {
            throw new IllegalArgumentException(field + " must contain 1 to " + limit + " characters");
        }
        return value.strip();
    }
}
