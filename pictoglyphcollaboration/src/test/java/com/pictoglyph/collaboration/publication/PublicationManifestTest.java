package com.pictoglyph.collaboration.publication;

import org.junit.jupiter.api.Test;
import java.nio.charset.StandardCharsets;
import static org.junit.jupiter.api.Assertions.*;

class PublicationManifestTest {
    private static final String VALID="""
            {"releaseKey":"fixture","sourceVersion":"test","observations":[{"sourceObservationId":1,"sourceRevision":2,"sourceSha256":"%s","cropSha256":"%s","sourceCitation":"Fixture citation","rightsEvidence":"Fixture clearance","metadataAssertions":[{"field":"material","value":"stone","status":"SOURCE_RECORDED","evidence":"Fixture evidence"}]}]}
            """.formatted("a".repeat(64),"b".repeat(64));

    @Test void validatesOnlyExplicitlyProjectedEvidence() throws Exception {
        assertEquals(1,PublicationManifest.parse(VALID.getBytes(StandardCharsets.UTF_8)).observations().size());
        assertThrows(Exception.class,()->PublicationManifest.parse(VALID.replace("\"sourceVersion\":\"test\"","\"sourceVersion\":\"test\",\"sourcePath\":\"private\"").getBytes(StandardCharsets.UTF_8)));
        assertThrows(IllegalArgumentException.class,()->PublicationManifest.parse(VALID.replace("Fixture clearance","").getBytes(StandardCharsets.UTF_8)));
        assertThrows(IllegalArgumentException.class,()->PublicationManifest.parse(VALID.replace("\"field\":\"material\"","\"field\":\"password\"").getBytes(StandardCharsets.UTF_8)));
    }
}
