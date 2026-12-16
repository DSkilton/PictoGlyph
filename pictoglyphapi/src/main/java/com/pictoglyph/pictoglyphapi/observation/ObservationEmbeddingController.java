package com.pictoglyph.pictoglyphapi.observation;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.List;

@RestController
@RequestMapping("/research/observations/{id}/revisions/{revision}")
public class ObservationEmbeddingController {
    private static final String TOKEN="X-PictoGlyph-Import-Token";
    private final ObservationEmbeddingService service;
    private final boolean enabled;
    private final String token;
    @Value("${pictoglyph.observations.local-read-enabled:false}")
    private boolean localReadEnabled;
    @Value("${server.address:}")
    private String serverAddress;

    public ObservationEmbeddingController(ObservationEmbeddingService service,@Value("${pictoglyph.observations.enabled:false}") boolean enabled,@Value("${pictoglyph.research-import.token:}") String token) {
        this.service=service;
        this.enabled=enabled;
        this.token=token;
    }

    public record GenerateRequest(boolean localResearchAllowed) {}

    @PostMapping("/embeddings")
    public ResponseEntity<ObservationEmbeddingRepository.Persisted> generate(@RequestHeader(value=TOKEN,required=false) String supplied,@PathVariable long id,@PathVariable int revision,@RequestBody GenerateRequest request) {
        access(supplied);
        var result=service.generate(id,revision,request.localResearchAllowed());
        return ResponseEntity.status(result.created()?HttpStatus.CREATED:HttpStatus.OK).body(result);
    }

    @GetMapping("/embeddings")
    public List<ObservationEmbeddingRepository.Stored> list(@RequestHeader(value=TOKEN,required=false) String supplied,@PathVariable long id,@PathVariable int revision) {
        readAccess(supplied);
        return service.list(id,revision);
    }

    @GetMapping("/similar")
    public ObservationEmbeddingService.Similarity similar(@RequestHeader(value=TOKEN,required=false) String supplied,@PathVariable long id,@PathVariable int revision,@RequestParam String profileKey,@RequestParam(defaultValue="10") int limit) {
        readAccess(supplied);
        return service.similar(id,revision,profileKey,limit);
    }

    private void readAccess(String supplied) {
        if (enabled && LocalObservationReadAccess.allowed(localReadEnabled, serverAddress)) return;
        access(supplied);
    }

    private void access(String supplied) {
        if (!enabled) throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE,"Observation API disabled");
        if (token==null || token.isBlank() || supplied==null || !MessageDigest.isEqual(token.getBytes(StandardCharsets.UTF_8),supplied.getBytes(StandardCharsets.UTF_8))) throw new ResponseStatusException(HttpStatus.UNAUTHORIZED,"Missing or invalid import token");
    }
}
