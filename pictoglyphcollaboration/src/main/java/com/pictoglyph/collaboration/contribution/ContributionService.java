package com.pictoglyph.collaboration.contribution;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.http.HttpStatus;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.core.RowMapper;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;

import java.sql.SQLException;
import java.time.Instant;
import java.util.List;
import java.util.Set;

@Service
public class ContributionService {
    private static final String VIEW = """
            SELECT c.id,c.observation_id,c.contributor_id,c.field_key,c.state,c.version,c.created_at,
                   o.source_revision,o.source_observation_id,o.release_id,r.release_key,v.revision,v.proposed_value,v.rationale,v.confidence,
                   COALESCE((SELECT jsonb_agg(jsonb_build_object('citation',e.citation,'locator',e.locator) ORDER BY e.id) FROM collaboration.contribution_evidence e WHERE e.contribution_id=c.id AND e.revision=v.revision),'[]'::jsonb) AS citations,
                   COALESCE((SELECT jsonb_agg(jsonb_build_object('revision',q.revision,'decision',q.decision,'reason',q.reason,'createdAt',q.created_at) ORDER BY q.id) FROM collaboration.contribution_review q WHERE q.contribution_id=c.id),'[]'::jsonb) AS reviews
            FROM collaboration.metadata_contribution c JOIN collaboration.published_observation o ON o.id=c.observation_id
            JOIN collaboration.publication_release r ON r.id=o.release_id
            JOIN LATERAL (SELECT * FROM collaboration.contribution_revision WHERE contribution_id=c.id ORDER BY revision DESC LIMIT 1) v ON true
            """;
    private final JdbcTemplate jdbc;
    private final ObjectMapper mapper;

    public ContributionService(JdbcTemplate jdbc,ObjectMapper mapper) { this.jdbc=jdbc; this.mapper=mapper; }

    @Transactional
    public View create(long actor,long observationId,int expectedSourceRevision,String field,ContributionDraft draft) {
        requireActor(actor,false);
        draft.validate(field);
        requirePublished(observationId,expectedSourceRevision);
        long id=jdbc.queryForObject("INSERT INTO collaboration.metadata_contribution(observation_id,contributor_id,field_key) VALUES (?,?,?) RETURNING id",Long.class,observationId,actor,field);
        append(id,1,draft);
        audit(actor,id,"CONTRIBUTION_CREATED");
        return view(id);
    }

    @Transactional
    public View revise(long actor,long id,int expectedVersion,ContributionDraft draft) {
        requireActor(actor,false);
        Locked row=owned(actor,id,expectedVersion);
        if (!Set.of("DRAFT","CHANGES_REQUESTED").contains(row.state())) throw conflict();
        requirePublished(row.observationId(),row.sourceRevision());
        draft.validate(row.field());
        int revision=jdbc.queryForObject("SELECT COALESCE(max(revision),0)+1 FROM collaboration.contribution_revision WHERE contribution_id=?",Integer.class,id);
        append(id,revision,draft);
        advance(id,expectedVersion,"DRAFT");
        audit(actor,id,"CONTRIBUTION_REVISED");
        return view(id);
    }

    @Transactional
    public View submit(long actor,long id,int expectedVersion) {
        requireActor(actor,false);
        Locked row=owned(actor,id,expectedVersion);
        if (!row.state().equals("DRAFT")) throw conflict();
        requirePublished(row.observationId(),row.sourceRevision());
        advance(id,expectedVersion,"SUBMITTED");
        audit(actor,id,"CONTRIBUTION_SUBMITTED");
        return view(id);
    }

    @Transactional
    public View withdraw(long actor,long id,int expectedVersion) {
        requireActor(actor,false);
        Locked row=owned(actor,id,expectedVersion);
        if (!Set.of("DRAFT","CHANGES_REQUESTED","SUBMITTED").contains(row.state())) throw conflict();
        advance(id,expectedVersion,"WITHDRAWN");
        audit(actor,id,"CONTRIBUTION_WITHDRAWN");
        return view(id);
    }

    @Transactional
    public View review(long reviewer,long id,int expectedVersion,String decision,String reason) {
        requireActor(reviewer,true);
        if (!Set.of("ACCEPTED","REJECTED","CHANGES_REQUESTED","DISPUTED").contains(decision) || reason==null || reason.isBlank() || reason.length()>8000) throw new IllegalArgumentException("Invalid review");
        Locked row=lock(id);
        if (row.contributorId()==reviewer) throw new ResponseStatusException(HttpStatus.FORBIDDEN,"Cannot review your own contribution");
        if (row.version()!=expectedVersion || !row.state().equals("SUBMITTED")) throw conflict();
        requirePublished(row.observationId(),row.sourceRevision());
        int revision=jdbc.queryForObject("SELECT max(revision) FROM collaboration.contribution_revision WHERE contribution_id=?",Integer.class,id);
        jdbc.update("INSERT INTO collaboration.contribution_review(contribution_id,revision,contributor_id,reviewer_id,decision,reason) VALUES (?,?,?,?,?,?)",id,revision,row.contributorId(),reviewer,decision,reason);
        advance(id,expectedVersion,decision);
        audit(reviewer,id,"CONTRIBUTION_REVIEWED");
        return view(id);
    }

    @Transactional(readOnly=true)
    public Page mine(long actor,long afterId,int limit) {
        requireActor(actor,false);
        validatePage(afterId,limit);
        return page(jdbc.query(VIEW+" WHERE c.contributor_id=? AND c.id>? ORDER BY c.id LIMIT ?",rowMapper(),actor,afterId,limit+1),limit);
    }

    @Transactional(readOnly=true)
    public Page pending(long reviewer,long afterId,int limit) {
        requireActor(reviewer,true);
        validatePage(afterId,limit);
        return page(jdbc.query(VIEW+" WHERE c.state='SUBMITTED' AND r.status='PUBLISHED' AND c.contributor_id<>? AND c.id>? ORDER BY c.id LIMIT ?",rowMapper(),reviewer,afterId,limit+1),limit);
    }

    private void requireActor(long actor,boolean review) {
        boolean allowed=Boolean.TRUE.equals(jdbc.queryForObject("""
                SELECT EXISTS(SELECT 1 FROM collaboration.user_account a
                JOIN collaboration.institution_domain d ON d.domain=a.email_domain AND d.institution_id=a.institution_id
                JOIN collaboration.institution i ON i.id=a.institution_id
                JOIN collaboration.user_role ur ON ur.account_id=a.id
                WHERE a.id=? AND a.status='ACTIVE' AND a.email_verified_at IS NOT NULL AND a.approved_at IS NOT NULL
                AND d.approved AND i.active AND (ur.role IN ('REVIEWER','ADMIN') OR (NOT ? AND ur.role='RESEARCHER')))
                """,Boolean.class,actor,review));
        if (!allowed) throw new ResponseStatusException(HttpStatus.FORBIDDEN,"Account not authorized");
    }

    private static void validatePage(long afterId,int limit) {
        if (afterId<0 || limit<1 || limit>100) throw new IllegalArgumentException("Invalid pagination");
    }

    private static Page page(List<View> results,int limit) {
        boolean more=results.size()>limit;
        List<View> rows=more?List.copyOf(results.subList(0,limit)):List.copyOf(results);
        return new Page(rows,more?rows.getLast().id():null);
    }

    private void requirePublished(long id,int revision) {
        var found=jdbc.queryForList("""
                SELECT o.id FROM collaboration.published_observation o JOIN collaboration.publication_release r ON r.id=o.release_id
                WHERE o.id=? AND o.source_revision=? AND r.status='PUBLISHED' FOR SHARE OF r
                """,Long.class,id,revision);
        if (found.isEmpty()) throw conflict();
    }

    private Locked lock(long id) {
        return jdbc.query("""
                SELECT c.id,c.observation_id,c.contributor_id,c.field_key,c.state,c.version,o.source_revision
                FROM collaboration.metadata_contribution c JOIN collaboration.published_observation o ON o.id=c.observation_id WHERE c.id=? FOR UPDATE OF c
                """,(rs,n)->new Locked(rs.getLong(1),rs.getLong(2),rs.getLong(3),rs.getString(4),rs.getString(5),rs.getInt(6),rs.getInt(7)),id).stream().findFirst().orElseThrow(ContributionService::missing);
    }

    private Locked owned(long actor,long id,int version) {
        Locked row=lock(id);
        if (row.contributorId()!=actor) throw missing();
        if (row.version()!=version) throw conflict();
        return row;
    }

    private void append(long id,int revision,ContributionDraft draft) {
        jdbc.update("INSERT INTO collaboration.contribution_revision(contribution_id,revision,proposed_value,rationale,confidence) VALUES (?,?,CAST(? AS jsonb),?,?)",id,revision,draft.proposedValue().toString(),draft.rationale(),draft.confidence());
        for (var citation:draft.citations()) jdbc.update("INSERT INTO collaboration.contribution_evidence(contribution_id,revision,citation,locator) VALUES (?,?,?,?)",id,revision,citation.citation(),citation.locator());
    }

    private void advance(long id,int version,String state) {
        if (jdbc.update("UPDATE collaboration.metadata_contribution SET state=?,version=version+1 WHERE id=? AND version=?",state,id,version)!=1) throw conflict();
    }

    private void audit(long actor,long id,String type) {
        jdbc.update("INSERT INTO collaboration.audit_event(actor_id,event_type,subject_type,subject_id) VALUES (?,?,'CONTRIBUTION',?)",actor,type,id);
    }

    private View view(long id) {
        return jdbc.query(VIEW+" WHERE c.id=?",rowMapper(),id).stream().findFirst().orElseThrow(ContributionService::missing);
    }

    private RowMapper<View> rowMapper() {
        return (rs,n)-> {
            try {
                return new View(rs.getLong("id"),rs.getLong("observation_id"),rs.getLong("source_observation_id"),rs.getInt("source_revision"),rs.getLong("release_id"),rs.getString("release_key"),rs.getString("field_key"),rs.getString("state"),rs.getInt("version"),rs.getInt("revision"),mapper.readTree(rs.getString("proposed_value")),rs.getString("rationale"),rs.getString("confidence"),mapper.readTree(rs.getString("citations")),mapper.readTree(rs.getString("reviews")),rs.getTimestamp("created_at").toInstant());
            } catch (com.fasterxml.jackson.core.JsonProcessingException e) {
                throw new SQLException("Invalid contribution evidence",e);
            }
        };
    }

    private static ResponseStatusException missing() { return new ResponseStatusException(HttpStatus.NOT_FOUND,"Contribution unavailable"); }
    private static ResponseStatusException conflict() { return new ResponseStatusException(HttpStatus.CONFLICT,"Contribution or publication has changed"); }

    private record Locked(long id,long observationId,long contributorId,String field,String state,int version,int sourceRevision) {}
    public record View(long id,long observationId,long sourceObservationId,int sourceRevision,long releaseId,String releaseKey,String field,String state,int version,int revision,JsonNode proposedValue,String rationale,String confidence,JsonNode citations,JsonNode reviews,Instant createdAt) {}
    public record Page(List<View> contributions,Long nextAfterId) {}
}
