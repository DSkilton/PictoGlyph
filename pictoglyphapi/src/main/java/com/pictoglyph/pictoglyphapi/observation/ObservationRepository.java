package com.pictoglyph.pictoglyphapi.observation;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.jdbc.core.RowMapper;
import org.springframework.stereotype.Repository;
import java.util.List;
import java.util.Optional;

@Repository
public class ObservationRepository {
    private final JdbcTemplate jdbc;
    private final ObjectMapper mapper;

    public ObservationRepository(JdbcTemplate jdbc, ObjectMapper mapper) {
        this.jdbc = jdbc;
        this.mapper = mapper;
    }

    public record SourceAsset(long id, String path, String sha256, String kind) {}
    public record Script(long id, String key, String name) {}
    public record SourceContext(long recordId, long imageAssetId, String sourceId, String recordType, String recordKey,
            String sourceUrl, String imageKind, String rightsStatement, String sourceSha256,
            com.fasterxml.jackson.databind.JsonNode suggestedAssertions) {}

    public Optional<SourceContext> context(long assetId) {
        return jdbc.query("""
                SELECT r.id AS record_id, a.id AS asset_id, r.source_id, r.record_type, r.record_key, r.source_url,
                       a.image_kind, a.rights_statement, a.sha256, r.archaeological_context, r.raw_record
                FROM public.research_image_asset a JOIN public.research_source_record r ON r.id = a.research_source_record_id
                WHERE a.id = ?
                """, (rs, n) -> {
            try {
                long recordId = rs.getLong("record_id");
                String sourceId = rs.getString("source_id");
                var assertions = new SourceMetadataMapper().map(recordId, sourceId,
                        mapper.readTree(rs.getString("archaeological_context")), mapper.readTree(rs.getString("raw_record")));
                return new SourceContext(recordId, rs.getLong("asset_id"), sourceId, rs.getString("record_type"), rs.getString("record_key"),
                        rs.getString("source_url"), rs.getString("image_kind"), rs.getString("rights_statement"), rs.getString("sha256"), assertions);
            } catch (JsonProcessingException error) {
                throw new java.sql.SQLException("Invalid source JSON", error);
            }
        }, assetId).stream().findFirst();
    }

    public Optional<SourceAsset> source(long id) {
        return jdbc.query("SELECT id, source_path, sha256, image_kind FROM public.research_image_asset WHERE id = ? FOR SHARE",
                (rs, n) -> new SourceAsset(rs.getLong("id"), rs.getString("source_path"), rs.getString("sha256"), rs.getString("image_kind")), id).stream().findFirst();
    }

    public long create(long assetId, String checksum) {
        return jdbc.queryForObject("INSERT INTO public.inscription_observation(image_asset_id, source_sha256) VALUES (?, ?) RETURNING id", Long.class, assetId, checksum);
    }

    public boolean lock(long id) {
        return !jdbc.queryForList("SELECT id FROM public.inscription_observation WHERE id = ? FOR UPDATE", Long.class, id).isEmpty();
    }

    public void append(long id, int revision, ObservationDraft draft, ObservationCrop crop) {
        ObservationGeometry g = draft.geometry();
        jdbc.update("INSERT INTO public.observation_crop(sha256, width, height, png) VALUES (?, ?, ?, ?) ON CONFLICT (sha256) DO NOTHING", crop.cropSha256(), g.width(), g.height(), crop.png());
        jdbc.update("""
                INSERT INTO public.observation_revision(observation_id, revision, source_width, source_height, x, y, width, height, crop_sha256,
                    script_id, language_id, symbol_identity_id, status, reviewer, evidence, metadata_assertions)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CAST(? AS jsonb))
                """, id, revision, crop.sourceWidth(), crop.sourceHeight(), g.x(), g.y(), g.width(), g.height(), crop.cropSha256(),
                draft.scriptId(), draft.languageId(), draft.symbolIdentityId(), draft.status().name(), draft.reviewer(), draft.evidence(), draft.metadataAssertions().toString());
    }

    public Optional<InscriptionObservation> current(long id) {
        return jdbc.query("SELECT * FROM public.current_inscription_observation WHERE id = ?", rowMapper(), id).stream().findFirst();
    }

    public List<InscriptionObservation> history(long id) {
        return jdbc.query("""
                SELECT o.id, o.image_asset_id, o.source_sha256, r.* FROM public.inscription_observation o
                JOIN public.observation_revision r ON r.observation_id = o.id WHERE o.id = ? ORDER BY r.revision
                """, rowMapper(), id);
    }

    public List<InscriptionObservation> list(long afterId, int limit) {
        return jdbc.query("SELECT * FROM public.current_inscription_observation WHERE id > ? ORDER BY id LIMIT ?", rowMapper(), afterId, limit);
    }

    public List<Script> scripts() {
        return jdbc.query("SELECT id, script_key, name FROM public.script ORDER BY name", (rs, n) -> new Script(rs.getLong("id"), rs.getString("script_key"), rs.getString("name")));
    }

    public Optional<byte[]> crop(long id, int revision) {
        return jdbc.query("""
                SELECT c.png FROM public.observation_revision r JOIN public.observation_crop c ON c.sha256 = r.crop_sha256
                WHERE r.observation_id = ? AND r.revision = ?
                """, (rs, n) -> rs.getBytes(1), id, revision).stream().findFirst();
    }

    private RowMapper<InscriptionObservation> rowMapper() {
        return (rs, n) -> {
            try {
                return new InscriptionObservation(rs.getLong("id"), rs.getLong("image_asset_id"), rs.getString("source_sha256"),
                        rs.getInt("revision"), rs.getInt("source_width"), rs.getInt("source_height"),
                        new ObservationGeometry(rs.getInt("x"), rs.getInt("y"), rs.getInt("width"), rs.getInt("height")), rs.getString("crop_sha256"),
                        rs.getObject("script_id", Long.class), rs.getObject("language_id", Long.class), rs.getObject("symbol_identity_id", Long.class),
                        ObservationStatus.valueOf(rs.getString("status")), rs.getString("reviewer"), rs.getString("evidence"),
                        mapper.readTree(rs.getString("metadata_assertions")), rs.getTimestamp("created_at").toInstant());
            } catch (JsonProcessingException error) {
                throw new java.sql.SQLException("Invalid stored assertion JSON", error);
            }
        };
    }
}
