package com.pictoglyph.pictoglyphapi.observation;

import com.fasterxml.jackson.databind.JsonNode;
import java.time.Instant;

public record InscriptionObservation(long id, long imageAssetId, String sourceSha256, int revision,
        int sourceWidth, int sourceHeight, ObservationGeometry geometry, String cropSha256,
        Long scriptId, Long languageId, Long symbolIdentityId, ObservationStatus status,
        String reviewer, String evidence, JsonNode metadataAssertions, Instant createdAt) {
    @com.fasterxml.jackson.annotation.JsonProperty("trainingApproved")
    public boolean trainingApproved() {
        return false;
    }
}
