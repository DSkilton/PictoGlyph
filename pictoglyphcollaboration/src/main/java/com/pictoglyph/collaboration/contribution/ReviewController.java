package com.pictoglyph.collaboration.contribution;

import com.pictoglyph.collaboration.identity.CollaborationPrincipal;
import jakarta.validation.Valid;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Size;
import org.springframework.http.ResponseEntity;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.web.bind.annotation.*;

@RestController
@RequestMapping("/api/reviews")
public class ReviewController {
    private final ContributionService contributions;

    public ReviewController(ContributionService contributions) { this.contributions=contributions; }

    @GetMapping("/pending")
    public ContributionService.Page pending(@AuthenticationPrincipal CollaborationPrincipal reviewer,@RequestParam(defaultValue="0") long afterId,@RequestParam(defaultValue="50") int limit) {
        return contributions.pending(reviewer.accountId(),afterId,limit);
    }

    @PostMapping("/{id}/decision")
    public ContributionService.View decision(@AuthenticationPrincipal CollaborationPrincipal reviewer,@PathVariable long id,@Valid @RequestBody Decision request) {
        return contributions.review(reviewer.accountId(),id,request.expectedVersion(),request.decision(),request.reason());
    }

    @ExceptionHandler(IllegalArgumentException.class)
    ResponseEntity<Void> invalid() { return ResponseEntity.badRequest().build(); }

    public record Decision(@Min(0) int expectedVersion,@NotBlank String decision,@NotBlank @Size(max=8000) String reason) {}
}
