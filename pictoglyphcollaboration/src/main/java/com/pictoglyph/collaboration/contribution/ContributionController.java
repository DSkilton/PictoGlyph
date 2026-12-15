package com.pictoglyph.collaboration.contribution;

import com.pictoglyph.collaboration.identity.CollaborationPrincipal;
import jakarta.validation.Valid;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Positive;
import jakarta.validation.constraints.Size;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.web.bind.annotation.*;

@RestController
@RequestMapping("/api/contributions")
public class ContributionController {
    private final ContributionService contributions;

    public ContributionController(ContributionService contributions) { this.contributions=contributions; }

    @GetMapping("/mine")
    public ContributionService.Page mine(@AuthenticationPrincipal CollaborationPrincipal actor,@RequestParam(defaultValue="0") long afterId,@RequestParam(defaultValue="50") int limit) {
        return contributions.mine(actor.accountId(),afterId,limit);
    }

    @PostMapping
    public ResponseEntity<ContributionService.View> create(@AuthenticationPrincipal CollaborationPrincipal actor,@Valid @RequestBody Create request) {
        return ResponseEntity.status(HttpStatus.CREATED).body(contributions.create(actor.accountId(),request.observationId(),request.sourceRevision(),request.field(),request.draft()));
    }

    @PostMapping("/{id}/revisions")
    public ContributionService.View revise(@AuthenticationPrincipal CollaborationPrincipal actor,@PathVariable long id,@Valid @RequestBody Revise request) {
        return contributions.revise(actor.accountId(),id,request.expectedVersion(),request.draft());
    }

    @PostMapping("/{id}/submit")
    public ContributionService.View submit(@AuthenticationPrincipal CollaborationPrincipal actor,@PathVariable long id,@Valid @RequestBody Version request) {
        return contributions.submit(actor.accountId(),id,request.expectedVersion());
    }

    @PostMapping("/{id}/withdraw")
    public ContributionService.View withdraw(@AuthenticationPrincipal CollaborationPrincipal actor,@PathVariable long id,@Valid @RequestBody Version request) {
        return contributions.withdraw(actor.accountId(),id,request.expectedVersion());
    }

    @ExceptionHandler(IllegalArgumentException.class)
    ResponseEntity<Void> invalid() { return ResponseEntity.badRequest().build(); }

    public record Create(@Positive long observationId,@Positive int sourceRevision,@NotBlank @Size(max=80) String field,@NotNull @Valid ContributionDraft draft) {}
    public record Revise(@Min(0) int expectedVersion,@NotNull @Valid ContributionDraft draft) {}
    public record Version(@Min(0) int expectedVersion) {}
}
