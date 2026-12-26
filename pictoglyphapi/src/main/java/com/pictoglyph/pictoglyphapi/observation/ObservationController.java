package com.pictoglyph.pictoglyphapi.observation;

import jakarta.validation.Valid;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Positive;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.dao.DataIntegrityViolationException;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.List;

@RestController
@RequestMapping("/research/observations")
public class ObservationController {
    private static final String TOKEN = "X-PictoGlyph-Import-Token";
    private final ObservationService service;
    private final boolean enabled;
    private final String token;
    @Value("${pictoglyph.observations.local-read-enabled:false}")
    private boolean localReadEnabled;
    @Value("${server.address:}")
    private String serverAddress;

    public ObservationController(ObservationService service, @Value("${pictoglyph.observations.enabled:false}") boolean enabled,
            @Value("${pictoglyph.research-import.token:}") String token) {
        this.service = service;
        this.enabled = enabled;
        this.token = token;
    }

    public record CreateRequest(@Positive long imageAssetId, @NotNull @Valid ObservationDraft draft) {}
    public record RevisionRequest(@Positive int expectedRevision, @NotNull @Valid ObservationDraft draft) {}

    @PostMapping
    public ResponseEntity<InscriptionObservation> create(@RequestHeader(value = TOKEN, required = false) String supplied, @Valid @RequestBody CreateRequest request) {
        access(supplied);
        return ResponseEntity.status(HttpStatus.CREATED).body(service.create(request.imageAssetId(), request.draft()));
    }

    @PostMapping("/{id}/revisions")
    public ResponseEntity<InscriptionObservation> revise(@RequestHeader(value = TOKEN, required = false) String supplied, @PathVariable long id, @Valid @RequestBody RevisionRequest request) {
        access(supplied);
        return ResponseEntity.status(HttpStatus.CREATED).body(service.revise(id, request.expectedRevision(), request.draft()));
    }

    @GetMapping("/{id}")
    public InscriptionObservation current(@RequestHeader(value = TOKEN, required = false) String supplied, @PathVariable long id) {
        readAccess(supplied);
        return service.current(id);
    }

    @GetMapping("/{id}/revisions")
    public List<InscriptionObservation> history(@RequestHeader(value = TOKEN, required = false) String supplied, @PathVariable long id) {
        readAccess(supplied);
        return service.history(id);
    }

    @GetMapping
    public List<InscriptionObservation> list(@RequestHeader(value = TOKEN, required = false) String supplied, @RequestParam(defaultValue = "0") long afterId, @RequestParam(defaultValue = "50") int limit) {
        readAccess(supplied);
        return service.list(afterId, limit);
    }

    @GetMapping("/scripts")
    public List<ObservationRepository.Script> scripts(@RequestHeader(value = TOKEN, required = false) String supplied) {
        readAccess(supplied);
        return service.scripts();
    }

    @GetMapping("/assets/{assetId}/context")
    public ObservationRepository.SourceContext context(@RequestHeader(value = TOKEN, required = false) String supplied, @PathVariable long assetId) {
        readAccess(supplied);
        return service.context(assetId);
    }

    @GetMapping(value = "/{id}/revisions/{revision}/crop", produces = MediaType.IMAGE_PNG_VALUE)
    public ResponseEntity<byte[]> crop(@RequestHeader(value = TOKEN, required = false) String supplied, @PathVariable long id, @PathVariable int revision) {
        readAccess(supplied);
        return ResponseEntity.ok().contentType(MediaType.IMAGE_PNG).header("Cache-Control", "no-store").body(service.crop(id, revision));
    }

    @ExceptionHandler(IllegalArgumentException.class)
    public ResponseEntity<java.util.Map<String, String>> invalid(IllegalArgumentException error) {
        return ResponseEntity.unprocessableEntity().body(java.util.Map.of("error", "Invalid observation or source evidence"));
    }

    @ExceptionHandler(DataIntegrityViolationException.class)
    public ResponseEntity<java.util.Map<String, String>> conflict(DataIntegrityViolationException error) {
        return ResponseEntity.status(HttpStatus.CONFLICT).body(java.util.Map.of("error", "Observation evidence conflicts with a database constraint"));
    }

    private void readAccess(String supplied) {
        if (enabled && LocalObservationReadAccess.allowed(localReadEnabled, serverAddress)) return;
        access(supplied);
    }

    private void access(String supplied) {
        if (!enabled) throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE, "Observation API disabled");
        if (token == null || token.isBlank() || supplied == null || !MessageDigest.isEqual(token.getBytes(StandardCharsets.UTF_8), supplied.getBytes(StandardCharsets.UTF_8))) {
            throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Missing or invalid import token");
        }
    }
}
