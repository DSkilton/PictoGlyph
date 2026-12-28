package com.pictoglyph.collaboration.research;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.mock.web.MockHttpServletRequest;
import org.springframework.web.server.ResponseStatusException;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

class ResearchControllerTest {
    @TempDir Path dir;

    @Test void disabledByDefault() {
        var controller = new ResearchController(new ObjectMapper(), "", false);
        assertEquals(204, controller.findings().getStatusCode().value());
        assertEquals(204, controller.model().getStatusCode().value());
        assertEquals(503, assertThrows(ResponseStatusException.class, () -> controller.recognise(new MockHttpServletRequest())).getStatusCode().value());
    }

    @Test void fixedReportRejectsInvalidInputAndPicksUpNewFile() throws IOException {
        var file = dir.resolve("approved.json");
        var controller = new ResearchController(new ObjectMapper(), file.toString(), false);
        assertThrows(ResponseStatusException.class, controller::findings);
        Files.writeString(file, "{}");
        assertThrows(ResponseStatusException.class, controller::findings);
        Files.writeString(file, """
                {"schemaVersion":1,"studyReport":{},"studies":[],"kuRoSummary":{},"kuRoCases":[]}
                """);
        assertEquals(200, controller.findings().getStatusCode().value());
        assertEquals("no-store", controller.findings().getHeaders().getCacheControl());
        Files.write(file, new byte[ResearchController.MAX_REPORT + 1]);
        assertThrows(ResponseStatusException.class, controller::findings);
    }

    @Test void cropMustBeSmallAndJpeg() {
        var controller = new ResearchController(new ObjectMapper(), "", true);
        var request = new MockHttpServletRequest();
        request.setContent(new byte[ResearchController.MAX_CROP + 1]);
        assertEquals(413, assertThrows(ResponseStatusException.class, () -> controller.recognise(request)).getStatusCode().value());
        request.setContent(new byte[4]);
        assertEquals(400, assertThrows(ResponseStatusException.class, () -> controller.recognise(request)).getStatusCode().value());
    }
}
