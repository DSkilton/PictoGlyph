package com.pictoglyph.pictoglyphapi.agent.context;

import com.pictoglyph.pictoglyphapi.entities.enums.ReviewStatus;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class ContextEvidenceTest {
    @Test
    void aDecisionRequiresAReviewerAndReasonAndCannotBeOverwritten() {
        var evidence = new ContextEvidence(ContextTarget.TRANSLATION_KEY, 4, ContextType.UNKNOWN, "Reading disputed", 0.1, "Catalogue p. 4");
        assertThat(evidence.getStatus()).isEqualTo(ReviewStatus.PENDING_REVIEW);
        assertThatThrownBy(() -> evidence.review(ReviewStatus.APPROVED, "", "Reason")).isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> evidence.review(ReviewStatus.APPROVED, "Jane", " ")).isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> evidence.review(ReviewStatus.PENDING_REVIEW, "Jane", "Reason")).isInstanceOf(IllegalArgumentException.class);
        assertThat(evidence.getReviewedAt()).isNull();

        evidence.review(ReviewStatus.REJECTED, "Jane", "Source does not describe this key");
        assertThatThrownBy(() -> evidence.review(ReviewStatus.APPROVED, "Other reviewer", "Different reason")).isInstanceOf(IllegalStateException.class);
        assertThat(evidence.getStatus()).isEqualTo(ReviewStatus.REJECTED);
        assertThat(evidence.getReviewer()).isEqualTo("Jane");
        assertThat(evidence.getDescription()).isEqualTo("Reading disputed");
        assertThat(evidence.getReviewReason()).isEqualTo("Source does not describe this key");
        assertThat(evidence.getReviewedAt()).isNotNull();
    }

    @Test
    void citesTheOriginalLocalRecordWhenARequestUrlMightContainCredentials() {
        var source = new ContextSource("https://example.invalid/catalogue?token=private", null, null);
        assertThat(source.citation(ContextTarget.SYMBOL, 3)).isEqualTo("SYMBOL:3");
        assertThatThrownBy(() -> new ContextEvidence(ContextTarget.SYMBOL, 3, ContextType.LEGAL, "Archive label", 0.5, "unknown"))
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    void rejectsMissingEvidenceInvalidTargetsAndNonFiniteOrUnboundedConfidence() {
        for (double confidence : new double[] {Double.NaN, Double.POSITIVE_INFINITY, -0.01, 1.01}) {
            assertThatThrownBy(() -> new ContextEvidence(ContextTarget.SYMBOL, 1, ContextType.ROYAL, "Inscribed seal", confidence, "Archive A"))
                    .isInstanceOf(IllegalArgumentException.class);
        }
        assertThatThrownBy(() -> new ContextEvidence(ContextTarget.SYMBOL, 0, ContextType.ROYAL, "Inscribed seal", 0.5, "Archive A")).isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> new ContextEvidence(ContextTarget.SYMBOL, 1, ContextType.ROYAL, "Inscribed seal", 0.5, " ")).isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> new ContextEvidence(ContextTarget.SYMBOL, 1, ContextType.ROYAL, "", 0.5, "Archive A")).isInstanceOf(IllegalArgumentException.class);
    }
}
