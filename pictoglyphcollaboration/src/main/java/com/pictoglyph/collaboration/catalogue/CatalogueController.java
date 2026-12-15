package com.pictoglyph.collaboration.catalogue;

import org.springframework.http.CacheControl;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

@RestController
@RequestMapping("/api/catalogue/observations")
public class CatalogueController {
    private final CatalogueService catalogue;

    public CatalogueController(CatalogueService catalogue) { this.catalogue = catalogue; }

    @GetMapping
    public CatalogueService.Page list(@RequestParam(required=false) Long releaseId,@RequestParam(defaultValue="0") long afterId,@RequestParam(defaultValue="50") int limit,@RequestParam(required=false) String script,@RequestParam(required=false) String missingField) {
        return catalogue.list(releaseId,afterId,limit,script,missingField);
    }

    @GetMapping("/{id}")
    public CatalogueService.Observation observation(@PathVariable long id) { return catalogue.find(id); }

    @GetMapping(value="/{id}/image",produces=MediaType.IMAGE_PNG_VALUE)
    public ResponseEntity<byte[]> image(@PathVariable long id) {
        return ResponseEntity.ok().cacheControl(CacheControl.noStore()).contentType(MediaType.IMAGE_PNG).body(catalogue.image(id));
    }

    @ExceptionHandler(IllegalArgumentException.class)
    ResponseEntity<Void> invalid() { return ResponseEntity.badRequest().build(); }
}
