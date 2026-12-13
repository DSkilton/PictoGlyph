package com.pictoglyph.pictoglyphapi.observation;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;

@Service
public class ObservationService {
    private final ObservationRepository repository;
    private final ObservationImageReader imageReader = new ObservationImageReader();
    private final String root;

    public ObservationService(ObservationRepository repository, @Value("${pictoglyph.research-images.root:}") String root) {
        this.repository = repository;
        this.root = root;
    }

    @Transactional
    public InscriptionObservation create(long assetId, ObservationDraft draft) {
        draft.validateAssertions();
        if (draft.status() != ObservationStatus.CANDIDATE) {
            throw new IllegalArgumentException("A new observation must start as CANDIDATE");
        }
        ObservationCrop crop = crop(assetId, draft.geometry());
        long id = repository.create(assetId, crop.sourceSha256());
        repository.append(id, 1, draft, crop);
        return current(id);
    }

    @Transactional
    public InscriptionObservation revise(long id, int expectedRevision, ObservationDraft draft) {
        draft.validateAssertions();
        if (!repository.lock(id)) {
            throw missing();
        }
        InscriptionObservation previous = current(id);
        if (previous.revision() != expectedRevision) {
            throw new ResponseStatusException(HttpStatus.CONFLICT, "Observation has a newer revision");
        }
        ObservationCrop crop = crop(previous.imageAssetId(), draft.geometry());
        if (!previous.sourceSha256().equals(crop.sourceSha256())) {
            throw new ResponseStatusException(HttpStatus.CONFLICT, "Original image evidence changed");
        }
        repository.append(id, Math.addExact(expectedRevision, 1), draft, crop);
        return current(id);
    }

    @Transactional(readOnly = true)
    public InscriptionObservation current(long id) {
        return repository.current(id).orElseThrow(ObservationService::missing);
    }

    @Transactional(readOnly = true)
    public List<InscriptionObservation> history(long id) {
        List<InscriptionObservation> revisions = repository.history(id);
        if (revisions.isEmpty()) throw missing();
        return revisions;
    }

    @Transactional(readOnly = true)
    public List<InscriptionObservation> list(long afterId, int limit) {
        if (afterId < 0 || limit < 1 || limit > 100) throw new IllegalArgumentException("Invalid pagination");
        return repository.list(afterId, limit);
    }

    @Transactional(readOnly = true)
    public List<ObservationRepository.Script> scripts() {
        return repository.scripts();
    }

    @Transactional(readOnly = true)
    public ObservationRepository.SourceContext context(long assetId) {
        return repository.context(assetId).orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND, "Image asset not found"));
    }

    @Transactional(readOnly = true)
    public byte[] crop(long id, int revision) {
        return repository.crop(id, revision).orElseThrow(ObservationService::missing);
    }

    private ObservationCrop crop(long assetId, ObservationGeometry geometry) {
        if (root == null || root.isBlank()) {
            throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE, "Research image root is not configured");
        }
        var source = repository.source(assetId).orElseThrow(() -> new ResponseStatusException(HttpStatus.NOT_FOUND, "Image asset not found"));
        if (source.sha256() == null || "REMOTE_MUSEUM_IMAGE_REFERENCE".equals(source.kind())) {
            throw new IllegalArgumentException("Only checksum-backed local assets can produce observations");
        }
        try {
            return imageReader.crop(Path.of(root), Path.of(source.path()), source.sha256(), geometry);
        } catch (IOException error) {
            throw new ResponseStatusException(HttpStatus.UNPROCESSABLE_ENTITY, "Source image could not be read or decoded", error);
        }
    }

    private static ResponseStatusException missing() {
        return new ResponseStatusException(HttpStatus.NOT_FOUND, "Observation or revision not found");
    }
}
