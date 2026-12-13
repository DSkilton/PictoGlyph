package com.pictoglyph.pictoglyphapi.observation;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/research/observations")
public class ReviewedObservationImportController {
    private final ReviewedObservationImportService service;
    private final boolean enabled;
    private final String token;

    public ReviewedObservationImportController(ReviewedObservationImportService service, @Value("${pictoglyph.observations.enabled:false}") boolean enabled,
            @Value("${pictoglyph.research-import.token:}") String token) {
        this.service=service; this.enabled=enabled; this.token=token;
    }

    @PostMapping("/import-reviewed")
    public ResponseEntity<ReviewedObservationImportService.Result> importReviewed(@RequestHeader(value="X-PictoGlyph-Import-Token",required=false) String supplied,
            @RequestBody ReviewedObservationImportService.Request request) {
        access(supplied);
        var result=service.importReviewed(request);
        return ResponseEntity.status(result.created()?HttpStatus.CREATED:HttpStatus.OK).body(result);
    }

    @GetMapping("/analysis")
    public List<Map<String,Object>> analysis(@RequestHeader(value="X-PictoGlyph-Import-Token",required=false) String supplied,@RequestParam String profileKey,@RequestParam(defaultValue="1000") int limit) {
        access(supplied); return service.analysis(profileKey,limit);
    }

    @ExceptionHandler(IllegalArgumentException.class)
    public ResponseEntity<Map<String,String>> invalid(IllegalArgumentException error) {
        return ResponseEntity.unprocessableEntity().body(Map.of("error","Invalid reviewed source, geometry, rights or profile"));
    }

    private void access(String supplied) {
        if (!enabled) throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE,"Observation API disabled");
        if (token==null || token.isBlank() || supplied==null || !MessageDigest.isEqual(token.getBytes(StandardCharsets.UTF_8),supplied.getBytes(StandardCharsets.UTF_8))) throw new ResponseStatusException(HttpStatus.UNAUTHORIZED,"Missing or invalid import token");
    }
}
