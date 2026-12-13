package com.pictoglyph.pictoglyphapi.observation;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.http.HttpStatus;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Repository;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;
import java.sql.SQLException;
import java.time.Instant;
import java.util.List;
import java.util.Optional;

@Repository
public class ObservationEmbeddingRepository {
    private final JdbcTemplate jdbc;
    private final ObjectMapper mapper;
    private final ObservationRepository observations;

    public ObservationEmbeddingRepository(JdbcTemplate jdbc, ObjectMapper mapper, ObservationRepository observations) {
        this.jdbc = jdbc;
        this.mapper = mapper;
        this.observations = observations;
    }

    public record Stored(long observationId, int revision, String profileKey, String cropSha256, int dimension, Instant createdAt) {}
    public record Candidate(long observationId, int revision, Long scriptId, String cropSha256, String sourceId, String imageKind, String rightsStatement, String sourceUrl, double[] vector) {}
    public record Persisted(Stored embedding, boolean created) {}

    public List<Stored> list(long id, int revision) {
        return jdbc.query("""
                SELECT e.observation_id, e.revision, p.profile_key, r.crop_sha256, e.dimension, e.created_at
                FROM public.observation_embedding e JOIN public.observation_embedding_profile p ON p.id = e.profile_id
                JOIN public.observation_revision r ON r.observation_id=e.observation_id AND r.revision=e.revision
                WHERE e.observation_id=? AND e.revision=? ORDER BY p.profile_key
                """, (rs,n) -> new Stored(rs.getLong(1),rs.getInt(2),rs.getString(3),rs.getString(4),rs.getInt(5),rs.getTimestamp(6).toInstant()), id, revision);
    }

    public Optional<Stored> find(long id, int revision, String key) {
        return list(id, revision).stream().filter(item -> item.profileKey().equals(key)).findFirst();
    }

    @Transactional
    public Persisted persist(long id, int revision, String checksum, ObservationEmbeddingContract.Profile profile, double[] vector) {
        ObservationEmbeddingContract.validateProfile(profile, mapper);
        ObservationEmbeddingContract.validateVector(vector);
        if (!observations.lock(id)) throw new ResponseStatusException(HttpStatus.NOT_FOUND, "Observation missing");
        InscriptionObservation current = observations.current(id).orElseThrow();
        if (current.revision() != revision || current.status() != ObservationStatus.CONFIRMED_SINGLE_SIGN || !current.cropSha256().equals(checksum)) throw new ResponseStatusException(HttpStatus.CONFLICT, "Observation changed during inference");
        jdbc.update("""
                INSERT INTO public.observation_embedding_profile(profile_key,model_name,model_revision,representation,dimension,configuration,configuration_sha256)
                VALUES (?,?,?,?,?,CAST(? AS jsonb),?) ON CONFLICT (profile_key) DO NOTHING
                """, profile.profileKey(),profile.modelName(),profile.modelRevision(),profile.representation(),profile.dimension(),profile.configurationJson(),profile.configurationSha256());
        List<Long> ids = jdbc.queryForList("""
                SELECT id FROM public.observation_embedding_profile WHERE profile_key=? AND model_name=? AND model_revision=? AND representation=? AND dimension=? AND configuration=CAST(? AS jsonb) AND configuration_sha256=?
                """, Long.class, profile.profileKey(),profile.modelName(),profile.modelRevision(),profile.representation(),profile.dimension(),profile.configurationJson(),profile.configurationSha256());
        if (ids.size() != 1) throw new ResponseStatusException(HttpStatus.CONFLICT, "Stored embedding profile differs");
        int inserted = jdbc.update("""
                INSERT INTO public.observation_embedding(observation_id,revision,profile_id,dimension,vector) VALUES (?,?,?,?,CAST(? AS jsonb))
                ON CONFLICT (observation_id,revision,profile_id) DO NOTHING
                """,id,revision,ids.getFirst(),profile.dimension(),json(vector));
        return new Persisted(find(id, revision, profile.profileKey()).orElseThrow(), inserted == 1);
    }

    public Optional<double[]> vector(long id, int revision, String key) {
        return jdbc.query("""
                SELECT e.vector FROM public.observation_embedding e JOIN public.observation_embedding_profile p ON p.id=e.profile_id
                WHERE e.observation_id=? AND e.revision=? AND p.profile_key=?
                """,(rs,n)->readVector(rs.getString(1)),id,revision,key).stream().findFirst();
    }

    public List<Candidate> candidates(long id, String key, String checksum) {
        return jdbc.query("""
                SELECT o.id,o.revision,o.script_id,o.crop_sha256,r.source_id,a.image_kind,a.rights_statement,r.source_url,e.vector
                FROM public.current_inscription_observation o
                JOIN public.observation_embedding e ON e.observation_id=o.id AND e.revision=o.revision
                JOIN public.observation_embedding_profile p ON p.id=e.profile_id
                JOIN public.research_image_asset a ON a.id=o.image_asset_id
                JOIN public.research_source_record r ON r.id=a.research_source_record_id
                WHERE o.id<>? AND o.status='CONFIRMED_SINGLE_SIGN' AND p.profile_key=? AND o.crop_sha256<>?
                ORDER BY o.id LIMIT 5001
                """,(rs,n)->new Candidate(rs.getLong(1),rs.getInt(2),rs.getObject(3,Long.class),rs.getString(4),rs.getString(5),rs.getString(6),rs.getString(7),rs.getString(8),readVector(rs.getString(9))),id,key,checksum);
    }

    private String json(double[] vector) {
        try { return mapper.writeValueAsString(vector); }
        catch (JsonProcessingException error) { throw new IllegalArgumentException("Invalid vector",error); }
    }

    private double[] readVector(String json) throws SQLException {
        try { return mapper.readValue(json,double[].class); }
        catch (JsonProcessingException error) { throw new SQLException("Invalid stored vector",error); }
    }
}
