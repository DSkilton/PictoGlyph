package com.pictoglyph.pictoglyphapi.agent.context;

import com.pictoglyph.pictoglyphapi.entities.enums.ReviewStatus;
import org.springframework.data.jpa.repository.JpaRepository;

import java.util.List;
import java.util.Optional;

interface ContextEvidenceRepository extends JpaRepository<ContextEvidence, Long> {
    List<ContextEvidence> findByTargetTypeAndTargetIdAndStatusOrderByIdAsc(ContextTarget targetType, long targetId, ReviewStatus status);

    Optional<ContextEvidence> findByTargetTypeAndTargetIdAndSuggestedContextAndEvidenceSourceAndDescription(
            ContextTarget targetType, long targetId, ContextType context, String source, String description);
}
