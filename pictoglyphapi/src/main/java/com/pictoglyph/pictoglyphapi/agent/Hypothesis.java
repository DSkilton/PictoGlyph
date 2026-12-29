package com.pictoglyph.pictoglyphapi.agent;

import lombok.Builder;
import java.util.List;

@Builder
public record Hypothesis(String conclusion, double confidence, List<Evidence> supportingEvidence,
                         List<Evidence> contradictingEvidence, Long candidateLanguageId) {}
