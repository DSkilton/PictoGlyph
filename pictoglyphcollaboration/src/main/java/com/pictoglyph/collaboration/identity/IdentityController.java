package com.pictoglyph.collaboration.identity;

import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Size;
import org.springframework.http.CacheControl;
import org.springframework.http.ResponseEntity;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.security.core.GrantedAuthority;
import org.springframework.security.web.csrf.CsrfToken;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.server.ResponseStatusException;
import org.springframework.http.HttpStatus;

import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api/auth")
public class IdentityController {
    private final RegistrationService registration;
    private final AcademicMail mail;
    private final AccountDirectory accounts;

    public IdentityController(RegistrationService registration, AcademicMail mail, AccountDirectory accounts) {
        this.registration = registration;
        this.mail = mail;
        this.accounts = accounts;
    }

    @GetMapping("/capabilities")
    public ResponseEntity<Map<String,String>> capabilities() {
        return ResponseEntity.ok().cacheControl(CacheControl.noStore()).body(Map.of("registrationMode", mail.registrationMode()));
    }

    @GetMapping("/csrf")
    public ResponseEntity<Map<String,String>> csrf(CsrfToken token) {
        return ResponseEntity.ok().cacheControl(CacheControl.noStore()).body(Map.of("headerName", token.getHeaderName(), "token", token.getToken()));
    }

    @GetMapping("/me")
    public ResponseEntity<SessionProfile> me(@AuthenticationPrincipal CollaborationPrincipal principal) {
        var profile = accounts.profile(principal.accountId()).orElseThrow(() -> new ResponseStatusException(HttpStatus.UNAUTHORIZED));
        List<String> roles = principal.getAuthorities().stream().map(GrantedAuthority::getAuthority).toList();
        return ResponseEntity.ok().cacheControl(CacheControl.noStore()).body(new SessionProfile(profile, roles));
    }

    @PostMapping("/register")
    public ResponseEntity<Void> register(@Valid @RequestBody Register request) {
        if (mail.registrationMode().equals("invitation")) {
            if (!registration.registerInvited(request.email(), request.displayName(), request.password(), request.invitationCode())) throw new ResponseStatusException(HttpStatus.BAD_REQUEST);
            return ResponseEntity.accepted().build();
        }
        mail.requireEnabled();
        registration.register(request.email(), request.displayName(), request.password()).ifPresent(mail::deliver);
        return ResponseEntity.accepted().build();
    }

    @PostMapping("/resend")
    public ResponseEntity<Void> resend(@Valid @RequestBody Address request) {
        mail.requireEnabled();
        registration.resend(request.email()).ifPresent(mail::deliver);
        return ResponseEntity.accepted().build();
    }

    @PostMapping("/verify-email")
    public ResponseEntity<Void> verify(@Valid @RequestBody Code request) {
        mail.requireEnabled();
        if (!registration.verify(request.code())) throw new ResponseStatusException(HttpStatus.BAD_REQUEST);
        return ResponseEntity.noContent().build();
    }

    @PostMapping("/request-reset")
    public ResponseEntity<Void> requestReset(@Valid @RequestBody Address request) {
        mail.requireEnabled();
        registration.requestReset(request.email()).ifPresent(mail::deliver);
        return ResponseEntity.accepted().build();
    }

    @PostMapping("/reset-password")
    public ResponseEntity<Void> reset(@Valid @RequestBody Reset request) {
        mail.requireEnabled();
        if (!registration.reset(request.code(), request.password())) throw new ResponseStatusException(HttpStatus.BAD_REQUEST);
        return ResponseEntity.noContent().build();
    }

    @ExceptionHandler(IllegalArgumentException.class)
    ResponseEntity<Map<String,String>> invalid() {
        return ResponseEntity.badRequest().body(Map.of("error", "Invalid email, code or passphrase"));
    }

    public record Register(@NotBlank @Size(max=254) String email, @NotBlank @Size(max=200) String displayName, @NotBlank @Size(max=72) String password, @Size(max=43) String invitationCode) {
        @Override public String toString() { return "Register[redacted]"; }
    }
    public record Address(@NotBlank @Size(max=254) String email) {}
    public record Code(@NotBlank @Size(max=43) String code) {
        @Override public String toString() { return "Code[redacted]"; }
    }
    public record Reset(@NotBlank @Size(max=43) String code, @NotBlank @Size(max=72) String password) {
        @Override public String toString() { return "Reset[redacted]"; }
    }
    public record SessionProfile(AccountDirectory.Profile profile, List<String> roles) {}
}
