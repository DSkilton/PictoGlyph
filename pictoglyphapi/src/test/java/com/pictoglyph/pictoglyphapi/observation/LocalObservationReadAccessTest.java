package com.pictoglyph.pictoglyphapi.observation;

import org.junit.jupiter.api.Test;
import org.springframework.mock.web.MockHttpServletRequest;
import static org.junit.jupiter.api.Assertions.*;

class LocalObservationReadAccessTest {
    @Test void requiresExplicitLocalReadAndGet() {
        var request = new MockHttpServletRequest("GET", "/research/observations");
        request.addHeader("Host", "127.0.0.1:8080");
        request.setRemoteAddr("127.0.0.1");
        assertTrue(LocalObservationReadAccess.allowed(true,"127.0.0.1",request));
        assertFalse(LocalObservationReadAccess.allowed(false,"127.0.0.1",request));
        assertFalse(LocalObservationReadAccess.allowed(true,"0.0.0.0",request));
        request.setMethod("POST");
        assertFalse(LocalObservationReadAccess.allowed(true,"127.0.0.1",request));
        request.setMethod("GET");
        request.setRemoteAddr("192.168.1.10");
        assertFalse(LocalObservationReadAccess.allowed(true,"127.0.0.1",request));
        request.setRemoteAddr("127.0.0.1");
        request.addHeader("Origin","https://other.example");
        assertFalse(LocalObservationReadAccess.allowed(true,"127.0.0.1",request));
    }
}
