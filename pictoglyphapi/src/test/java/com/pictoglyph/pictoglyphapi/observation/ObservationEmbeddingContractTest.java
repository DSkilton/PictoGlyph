package com.pictoglyph.pictoglyphapi.observation;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;
import java.nio.charset.StandardCharsets;
import static org.junit.jupiter.api.Assertions.*;

class ObservationEmbeddingContractTest {
    @Test void vectorValidationAndCosine() {
        double[] a=new double[768]; a[0]=1;
        double[] b=new double[768]; b[1]=1;
        assertEquals(1,ObservationEmbeddingContract.cosine(a,a),1e-12);
        assertEquals(0,ObservationEmbeddingContract.cosine(a,b),1e-12);
        b[0]=Double.NaN;
        assertThrows(IllegalArgumentException.class,()->ObservationEmbeddingContract.validateVector(b));
        assertThrows(IllegalArgumentException.class,()->ObservationEmbeddingContract.validateVector(new double[768]));
        assertThrows(IllegalArgumentException.class,()->ObservationEmbeddingContract.validateVector(new double[2]));
    }

    @Test void profileVerification() {
        String config="{\"model\":\""+ObservationEmbeddingContract.MODEL+"\",\"revision\":\""+ObservationEmbeddingContract.REVISION+"\",\"representation\":\"RAW_VISUAL\",\"dimension\":768,\"input\":\"RGB\",\"layout\":\"CHW\",\"normalization\":\"l2\",\"device\":\"cpu\",\"dtype\":\"float32\",\"encoderSha256\":\""+"a".repeat(64)+"\",\"runtime\":{}}";
        String hash=ObservationEmbeddingContract.sha(config.getBytes(StandardCharsets.UTF_8));
        var profile=new ObservationEmbeddingContract.Profile("siglip2-rgb-"+hash,ObservationEmbeddingContract.MODEL,ObservationEmbeddingContract.REVISION,"RAW_VISUAL",768,config,hash);
        assertDoesNotThrow(()->ObservationEmbeddingContract.validateProfile(profile,new ObjectMapper()));
        var tampered=new ObservationEmbeddingContract.Profile(profile.profileKey(),profile.modelName(),profile.modelRevision(),profile.representation(),768,config+" ",hash);
        assertThrows(IllegalArgumentException.class,()->ObservationEmbeddingContract.validateProfile(tampered,new ObjectMapper()));
    }
}
