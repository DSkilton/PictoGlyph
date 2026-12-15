package com.pictoglyph.collaboration.catalogue;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.http.HttpStatus;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.core.RowMapper;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;

import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.sql.SQLException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;

@Service
public class CatalogueService {
    private static final String SELECT = """
            SELECT o.id,o.release_id,r.release_key,o.source_observation_id,o.source_revision,o.source_sha256,o.crop_sha256,o.script_key,o.script_name,o.language_name,o.symbol_code,
                   o.source_citation,o.rights_evidence,o.metadata_assertions,o.image_png IS NOT NULL AS has_image
            FROM collaboration.published_observation o JOIN collaboration.publication_release r ON r.id=o.release_id
            """;
    private final JdbcTemplate jdbc;
    private final ObjectMapper mapper;

    public CatalogueService(JdbcTemplate jdbc, ObjectMapper mapper) {
        this.jdbc = jdbc;
        this.mapper = mapper;
    }

    @Transactional(readOnly = true)
    public Page list(Long releaseId, long afterId, int limit, String script, String missingField) {
        if (afterId < 0 || limit < 1 || limit > 100 || (releaseId != null && releaseId < 1)) throw new IllegalArgumentException("Invalid pagination");
        if (script != null && !script.matches("[a-z][a-z0-9_-]{1,79}")) throw new IllegalArgumentException("Invalid script");
        if (missingField != null) FieldPolicy.requireField(missingField);
        List<Long> releases = releaseId == null
                ? jdbc.queryForList("SELECT id FROM collaboration.publication_release WHERE status='PUBLISHED' ORDER BY published_at DESC,id DESC LIMIT 1", Long.class)
                : jdbc.queryForList("SELECT id FROM collaboration.publication_release WHERE status='PUBLISHED' AND id=?", Long.class, releaseId);
        if (releases.isEmpty()) {
            if (releaseId != null) throw missing();
            return new Page(null, List.of(), null);
        }
        long release = releases.getFirst();
        StringBuilder sql = new StringBuilder(SELECT + " WHERE r.status='PUBLISHED' AND o.release_id=? AND o.id>?");
        List<Object> parameters = new ArrayList<>(List.of(release, afterId));
        if (script != null) {
            sql.append(" AND o.script_key=?");
            parameters.add(script);
        }
        if (missingField != null) {
            switch (missingField) {
                case "script" -> sql.append(" AND o.script_key IS NULL");
                case "language" -> sql.append(" AND o.language_name IS NULL");
                case "symbol_identity" -> sql.append(" AND o.symbol_code IS NULL");
                default -> {}
            }
            sql.append("""
                     AND NOT EXISTS (SELECT 1 FROM jsonb_array_elements(o.metadata_assertions) a
                     WHERE a->>'field'=? AND a->'value' IS NOT NULL AND a->'value'<>'null'::jsonb
                     AND a->>'status' IN ('SOURCE_RECORDED','VERIFIED'))
                    """);
            parameters.add(missingField);
        }
        sql.append(" ORDER BY o.id LIMIT ?");
        parameters.add(limit + 1);
        List<Observation> results = jdbc.query(sql.toString(), mapper(), parameters.toArray());
        boolean more = results.size() > limit;
        List<Observation> page = more ? List.copyOf(results.subList(0, limit)) : List.copyOf(results);
        return new Page(release, page, more ? page.getLast().id() : null);
    }

    @Transactional(readOnly = true)
    public Observation find(long id) {
        return jdbc.query(SELECT + " WHERE o.id=? AND r.status='PUBLISHED'", mapper(), id).stream().findFirst().orElseThrow(CatalogueService::missing);
    }

    @Transactional(readOnly = true)
    public byte[] image(long id) {
        return jdbc.query("""
                SELECT o.image_png,o.image_sha256 FROM collaboration.published_observation o JOIN collaboration.publication_release r ON r.id=o.release_id
                WHERE o.id=? AND r.status='PUBLISHED' AND o.image_png IS NOT NULL AND btrim(o.image_rights_evidence)<>''
                """, (rs,n) -> {
            byte[] png = rs.getBytes(1);
            if (!sha256(png).equals(rs.getString(2))) throw new IllegalStateException("Published image integrity check failed");
            return png;
        }, id).stream().findFirst().orElseThrow(CatalogueService::missing);
    }

    private RowMapper<Observation> mapper() {
        return (rs,n) -> {
            try {
                return new Observation(rs.getLong("id"),rs.getLong("release_id"),rs.getString("release_key"),rs.getLong("source_observation_id"),rs.getInt("source_revision"),rs.getString("source_sha256"),rs.getString("crop_sha256"),rs.getString("script_key"),rs.getString("script_name"),rs.getString("language_name"),rs.getString("symbol_code"),rs.getString("source_citation"),rs.getString("rights_evidence"),mapper.readTree(rs.getString("metadata_assertions")),rs.getBoolean("has_image"));
            } catch (com.fasterxml.jackson.core.JsonProcessingException e) {
                throw new SQLException("Invalid published assertions",e);
            }
        };
    }

    public static String sha256(byte[] bytes) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 unavailable",e);
        }
    }

    private static ResponseStatusException missing() { return new ResponseStatusException(HttpStatus.NOT_FOUND, "Published observation unavailable"); }

    public record Observation(long id,long releaseId,String releaseKey,long sourceObservationId,int sourceRevision,String sourceSha256,String cropSha256,String scriptKey,String scriptName,String languageName,String symbolCode,String sourceCitation,String rightsEvidence,JsonNode metadataAssertions,boolean hasImage) {}
    public record Page(Long releaseId,List<Observation> observations,Long nextAfterId) {}
}
