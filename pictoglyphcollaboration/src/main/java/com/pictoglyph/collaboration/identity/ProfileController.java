package com.pictoglyph.collaboration.identity;

import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Positive;
import jakarta.validation.constraints.Size;
import org.springframework.http.ResponseEntity;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.bind.annotation.*;

import java.util.HashSet;
import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api/auth")
public class ProfileController {
    private final ProfileService profiles;

    public ProfileController(ProfileService profiles) { this.profiles=profiles; }

    @GetMapping("/specialisms")
    public List<Specialism> specialisms() { return profiles.specialisms(); }

    @GetMapping("/profile")
    public List<Specialism> selected(@AuthenticationPrincipal CollaborationPrincipal actor) { return profiles.selected(actor.accountId()); }

    @PutMapping("/profile")
    public ResponseEntity<Void> update(@AuthenticationPrincipal CollaborationPrincipal actor,@Valid @RequestBody ProfileUpdate request) {
        profiles.update(actor.accountId(),request);
        return ResponseEntity.noContent().build();
    }

    @ExceptionHandler(IllegalArgumentException.class)
    ResponseEntity<Map<String,String>> invalid() { return ResponseEntity.badRequest().body(Map.of("error","Invalid profile or ORCID")); }

    public record Specialism(long id,String name) {}
    public record ProfileUpdate(@NotBlank @Size(max=200) String displayName,@Size(max=19) String orcid,@Size(max=2000) String biography,@NotNull @Size(max=20) List<@NotNull @Positive Long> specialismIds) {}
}

@Service
class ProfileService {
    private final JdbcTemplate jdbc;
    ProfileService(JdbcTemplate jdbc) { this.jdbc=jdbc; }

    List<ProfileController.Specialism> specialisms() {
        return jdbc.query("SELECT id,name FROM collaboration.specialism ORDER BY name LIMIT 500",(rs,n)->new ProfileController.Specialism(rs.getLong(1),rs.getString(2)));
    }

    List<ProfileController.Specialism> selected(long accountId) {
        return jdbc.query("SELECT s.id,s.name FROM collaboration.specialism s JOIN collaboration.researcher_specialism rs ON rs.specialism_id=s.id WHERE rs.account_id=? ORDER BY s.name",(rs,n)->new ProfileController.Specialism(rs.getLong(1),rs.getString(2)),accountId);
    }

    @Transactional
    public void update(long actor,ProfileController.ProfileUpdate request) {
        String orcid=request.orcid()==null || request.orcid().isBlank()?null:request.orcid().strip();
        if (orcid!=null && !validOrcid(orcid)) throw new IllegalArgumentException("Invalid ORCID");
        if (new HashSet<>(request.specialismIds()).size()!=request.specialismIds().size()) throw new IllegalArgumentException("Duplicate specialism");
        for (long id:request.specialismIds()) if (!Boolean.TRUE.equals(jdbc.queryForObject("SELECT EXISTS(SELECT 1 FROM collaboration.specialism WHERE id=?)",Boolean.class,id))) throw new IllegalArgumentException("Unknown specialism");
        if (jdbc.update("UPDATE collaboration.researcher_profile SET display_name=?,orcid=?,biography=?,updated_at=now() WHERE account_id=?",request.displayName().strip(),orcid,request.biography(),actor)!=1) throw new IllegalArgumentException("Profile unavailable");
        jdbc.update("DELETE FROM collaboration.researcher_specialism WHERE account_id=?",actor);
        for (long id:request.specialismIds()) jdbc.update("INSERT INTO collaboration.researcher_specialism(account_id,specialism_id) VALUES (?,?)",actor,id);
        jdbc.update("INSERT INTO collaboration.audit_event(actor_id,event_type,subject_type,subject_id) VALUES (?,'PROFILE_UPDATED','ACCOUNT',?)",actor,actor);
    }

    static boolean validOrcid(String orcid) {
        if (orcid==null || !orcid.matches("[0-9]{4}-[0-9]{4}-[0-9]{4}-[0-9]{3}[0-9X]")) return false;
        String digits=orcid.replace("-","");
        int total=0;
        for (int i=0;i<15;i++) total=(total+Character.digit(digits.charAt(i),10))*2;
        int check=(12-total%11)%11;
        return digits.charAt(15)==(check==10?'X':(char)('0'+check));
    }
}
