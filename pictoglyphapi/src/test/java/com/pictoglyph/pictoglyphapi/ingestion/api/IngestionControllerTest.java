package com.pictoglyph.pictoglyphapi.ingestion.api;

import com.pictoglyph.pictoglyphapi.ingestion.ApiSymbolIngestionService;
import com.pictoglyph.pictoglyphapi.ingestion.FolderSymbolIngestionService;
import com.pictoglyph.pictoglyphapi.ingestion.IngestionJobService;
import com.pictoglyph.pictoglyphapi.ingestion.SourceMappingProposalService;
import org.junit.jupiter.api.Test;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

class IngestionControllerTest {
    @Test
    void invalidFolderInputIsAClientError() throws Exception {
        var folders = mock(FolderSymbolIngestionService.class);
        when(folders.ingestFolder(3L, "missing")).thenThrow(new IllegalArgumentException("Folder does not exist"));
        var controller = new IngestionController(folders, mock(IngestionJobService.class), mock(ApiSymbolIngestionService.class), mock(SourceMappingProposalService.class));
        var mvc = MockMvcBuilders.standaloneSetup(controller).build();

        mvc.perform(post("/ingestion/folders").contentType(MediaType.APPLICATION_JSON)
                .content("""
                        {"languageId":3,"folderPath":"missing"}
                        """)).andExpect(status().isBadRequest());
    }
}
