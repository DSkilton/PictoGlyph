package com.pictoglyph.collaboration.contribution;

import com.fasterxml.jackson.databind.JsonNode;
import com.pictoglyph.collaboration.catalogue.FieldPolicy;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotEmpty;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Size;

import java.util.List;
import java.util.Set;

public record ContributionDraft(@NotNull JsonNode proposedValue,@NotBlank @Size(max=8000) String rationale,@NotBlank String confidence,@NotEmpty @Size(max=10) List<@NotNull @Valid Citation> citations) {
    public void validate(String field) {
        FieldPolicy.validateValue(field, proposedValue);
        if (rationale == null || rationale.isBlank() || rationale.length() > 8000 || !Set.of("UNKNOWN","LOW","MODERATE","HIGH").contains(confidence) || citations == null || citations.isEmpty() || citations.size() > 10) throw new IllegalArgumentException("Invalid contribution");
        for (Citation citation : citations) {
            if (citation == null || citation.citation() == null || citation.citation().isBlank() || citation.citation().length() > 4000 || (citation.locator()!=null && citation.locator().length()>1000)) throw new IllegalArgumentException("Evidence citation required");
        }
    }

    public record Citation(@NotBlank @Size(max=4000) String citation,@Size(max=1000) String locator) {}
}
