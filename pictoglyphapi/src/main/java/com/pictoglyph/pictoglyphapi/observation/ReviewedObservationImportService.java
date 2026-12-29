package com.pictoglyph.pictoglyphapi.observation;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.pictoglyph.pictoglyphapi.ingestion.research.ResearchRecordService;
import com.pictoglyph.pictoglyphapi.ingestion.research.ResearchRecordRequest;
import com.pictoglyph.pictoglyphapi.ingestion.research.ResearchImageAssetRequest;
import org.springframework.beans.factory.annotation.Value;
import jakarta.persistence.EntityManager;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;
import org.springframework.http.HttpStatus;
import java.nio.file.Files;
import java.nio.file.Path;
import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

@Service
public class ReviewedObservationImportService {
    private static final List<String> CONTEXT_FIELDS = Stream.concat(SourceMetadataMapper.ARTEFACT_FIELDS.stream(), Stream.of("style", "region", "period", "site")).toList();
    private static final List<String> SOURCE_FIELDS = Stream.concat(CONTEXT_FIELDS.stream(), Stream.of("source_document", "document_component", "gardiner_label", "chronology", "geography", "confidence")).toList();

    private final JdbcTemplate jdbc;
    private final ObjectMapper mapper;
    private final ObservationService observations;
    private final ResearchRecordService research;
    private final String root;
    private final boolean researchImportEnabled;
    private final EntityManager entityManager;

    public ReviewedObservationImportService(JdbcTemplate jdbc, ObjectMapper mapper, ObservationService observations, ResearchRecordService research, EntityManager entityManager,
            @Value("${pictoglyph.research-images.root:}") String root, @Value("${pictoglyph.research-import.enabled:false}") boolean researchImportEnabled) {
        this.jdbc = jdbc;
        this.mapper = mapper;
        this.observations = observations;
        this.research = research;
        this.entityManager = entityManager;
        this.root = root;
        this.researchImportEnabled = researchImportEnabled;
    }

    public record Request(String sourcePath, String sourceSha256, String collection, String recordKey, String sourceUrl, JsonNode rawEvidence,
            ObservationGeometry geometry, String reviewer, String evidence, String rightsEvidence, boolean localResearchAllowed, String scriptKey, Map<String,String> context, String contextEvidence) {}
    public record Result(InscriptionObservation observation, boolean created) {}

    static void validate(Request r) {
        if (r == null || !r.localResearchAllowed() || r.geometry() == null || !valid(r.sourcePath(), 4096) || !valid(r.sourceUrl(), 4096)
                || !valid(r.reviewer(), 200) || !valid(r.evidence(), 4000) || !valid(r.rightsEvidence(), 2000)
                || r.sourceSha256() == null || !r.sourceSha256().matches("[0-9a-f]{64}") || r.recordKey() == null || !r.recordKey().matches("[0-9a-f]{64}")
                || (r.scriptKey() != null && !r.scriptKey().matches("[a-z][a-z0-9_-]{1,79}"))
                || r.collection() == null || !r.collection().matches("[a-z0-9][a-z0-9_-]{0,75}") || r.rawEvidence() == null || !r.rawEvidence().isObject() || r.rawEvidence().toString().length() > 100000
                || !r.sourceSha256().equals(r.rawEvidence().path("image_sha256").asText()) || !r.collection().equals(r.rawEvidence().path("collection").asText())
                || !"unassigned".equals(r.rawEvidence().path("partition").asText("unassigned")) || "reserved".equals(r.rawEvidence().path("source_partition").asText())
                || r.rawEvidence().path("training_approved").asBoolean(false) || r.rawEvidence().path("canonical_observation").asBoolean(false)) {
            throw new IllegalArgumentException("Invalid reviewed crop, rights or source evidence");
        }
        if (r.context()!=null && !r.context().isEmpty() && (!valid(r.contextEvidence(),2000) || r.context().entrySet().stream().anyMatch(e -> !CONTEXT_FIELDS.contains(e.getKey()) || !valid(e.getValue(),1000)))) throw new IllegalArgumentException("Context requires source evidence and allowed fields");
    }

    private static boolean valid(String value, int max) { return value != null && !value.isBlank() && value.length() <= max; }

    @Transactional
    public Result importReviewed(Request request) {
        validate(request);
        if (root == null || root.isBlank()) throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE, "Research image root not configured");
        Path actual;
        try {
            Path trusted = Path.of(root).toRealPath();
            Path requested = Path.of(request.sourcePath());
            if (!requested.isAbsolute() || Files.isSymbolicLink(requested)) throw new IllegalArgumentException("Absolute non-link image required");
            actual = requested.toRealPath();
            if (!actual.startsWith(trusted)) throw new IllegalArgumentException("Outside research root");
            new ObservationImageReader().crop(trusted, actual, request.sourceSha256(), request.geometry());
        } catch (IOException error) {
            throw new ResponseStatusException(HttpStatus.UNPROCESSABLE_ENTITY, "Cannot verify reviewed image", error);
        }
        jdbc.query("SELECT pg_advisory_xact_lock(hashtextextended(?,0))", (rs,n) -> 1, request.sourceSha256());
        List<Long> assets = jdbc.queryForList("SELECT id FROM public.research_image_asset WHERE source_path=? AND sha256=? ORDER BY id FOR UPDATE", Long.class, actual.toString(), request.sourceSha256());
        if (assets.size() > 1) throw conflict("Ambiguous existing source asset");
        long assetId = assets.isEmpty() ? register(request, actual) : assets.getFirst();
        Long scriptId = null;
        if (request.scriptKey() != null) {
            var scripts = jdbc.queryForList("SELECT id FROM public.script WHERE script_key=?",Long.class,request.scriptKey());
            if (scripts.size()!=1) throw new IllegalArgumentException("Unregistered script key");
            scriptId = scripts.getFirst();
        }
        var g = request.geometry();
        List<Long> existing = jdbc.queryForList("""
                SELECT DISTINCT o.id FROM public.inscription_observation o JOIN public.observation_revision r ON r.observation_id=o.id
                WHERE o.image_asset_id=? AND o.source_sha256=? AND r.x=? AND r.y=? AND r.width=? AND r.height=?
                ORDER BY o.id
                """, Long.class, assetId, request.sourceSha256(), g.x(), g.y(), g.width(), g.height());
        if (existing.size() > 1) throw conflict("Multiple prior observations match this crop");
        if (!existing.isEmpty()) {
            InscriptionObservation prior = observations.current(existing.getFirst());
            if (prior.status() != ObservationStatus.CONFIRMED_SINGLE_SIGN || !prior.geometry().equals(g) || (scriptId != null && !scriptId.equals(prior.scriptId()))) throw conflict("Existing observation requires manual review; no revisions changed");
            return new Result(prior, false);
        }
        var context = observations.context(assetId);
        ArrayNode assertions = mapper.createArrayNode();
        if (context.suggestedAssertions().isArray()) assertions.addAll((ArrayNode) context.suggestedAssertions());
        appendSourceAssertions(assertions, request);
        if (scriptId != null) {
            var assertion = assertions.addObject();
            assertion.put("field","script"); assertion.put("value",request.scriptKey()); assertion.put("scope","OBSERVATION"); assertion.put("status","VERIFIED"); assertion.put("reviewer",request.reviewer()); assertion.put("evidence",request.evidence());
        }
        if (request.context()!=null) request.context().entrySet().stream().sorted(Map.Entry.comparingByKey()).forEach(entry -> {
            var assertion=assertions.addObject();
            assertion.put("field",entry.getKey()); assertion.put("value",entry.getValue()); assertion.put("status","SOURCE_RECORDED"); assertion.put("scope","OBSERVATION"); assertion.put("reviewer",request.reviewer()); assertion.put("evidence",request.contextEvidence());
        });
        var rights = assertions.addObject();
        rights.put("field", "local_research_permission"); rights.put("value", request.rightsEvidence()); rights.put("status", "SOURCE_RECORDED"); rights.put("scope", "REVIEWER_DECLARATION"); rights.put("evidence", "Reviewer declaration: " + request.reviewer());
        String evidence = request.evidence() + " | Review source: " + request.collection() + "/" + request.recordKey();
        var candidate = observations.create(assetId, new ObservationDraft(g, scriptId, null, null, ObservationStatus.CANDIDATE, request.reviewer(), evidence, assertions));
        var confirmed = observations.revise(candidate.id(), candidate.revision(), new ObservationDraft(g, scriptId, null, null, ObservationStatus.CONFIRMED_SINGLE_SIGN, request.reviewer(), evidence, assertions));
        return new Result(confirmed, true);
    }

    static void appendSourceAssertions(ArrayNode assertions, Request r) {
        JsonNode raw = r.rawEvidence();
        add(assertions, "script_hint", raw.get("source_script_hint"), "source_script_hint", r);
        add(assertions, "language_hint", raw.get("source_language_code"), "source_language_code", r);
        JsonNode meta = raw.path("source_row_metadata");
        for (String field : SOURCE_FIELDS) {
            add(assertions, field, meta.get(field), "source_row_metadata/"+field, r);
        }
    }

    private static void add(ArrayNode assertions, String field, JsonNode value, String path, Request r) {
        if (value == null || value.isNull() || value.isContainerNode() || value.asText().length() > 1000 || value.asText().isBlank() || List.of("-", "?", "unknown", "n/a", "none", "null").contains(value.asText().strip().toLowerCase(java.util.Locale.ROOT))) return;
        var assertion = assertions.addObject();
        assertion.put("field",field); assertion.set("value",value.deepCopy()); assertion.put("status","SOURCE_RECORDED"); assertion.put("scope","EXPLORATORY_SOURCE_HINT"); assertion.put("evidence", "exploratory:"+r.collection()+"/"+r.recordKey()+"/"+path);
    }

    private long register(Request r, Path path) {
        if (!researchImportEnabled) throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE, "Research record import disabled");
        String sourceId = "exploratory-" + r.collection();
        String recordKey = "image:" + r.recordKey();
        String assetKey = r.sourceSha256();
        var provenance = mapper.createObjectNode().put("trainingDataApproved",false).put("sourceBasis","EXPLORATORY_LOCAL_IMAGE").put("sourceImageSha256",r.sourceSha256());
        var response = research.importRecord(new ResearchRecordRequest(sourceId,recordKey,"IMAGE_ONLY",r.sourceUrl(),mapper.createObjectNode(),r.rawEvidence(),provenance,List.of()));
        var analysis = mapper.createObjectNode().put("trainingDataApproved",false).put("sourceBasis","REVIEW_QUEUE");
        entityManager.flush();
        research.attachImageAsset(sourceId,recordKey,new ResearchImageAssetRequest(assetKey,path.toString(),"LOCAL_RESEARCH_IMAGE","REVIEW_SOURCE_LICENCE",r.sourceSha256(),analysis));
        entityManager.flush();
        return jdbc.queryForObject("SELECT id FROM public.research_image_asset WHERE research_source_record_id=? AND asset_key=?",Long.class,response.recordId(),assetKey);
    }

    @Transactional(readOnly = true)
    public List<Map<String,Object>> analysis(String profileKey, int limit) {
        if (profileKey == null || !profileKey.matches("siglip2-rgb-[0-9a-f]{64}") || limit < 1 || limit > 5000) throw new IllegalArgumentException("Invalid analysis profile or limit");
        return jdbc.query("""
                SELECT o.id, o.revision, o.crop_sha256, o.script_id, o.metadata_assertions, a.image_kind, a.rights_statement, r.source_id, r.source_url, e.vector
                FROM public.current_inscription_observation o JOIN public.observation_embedding e ON e.observation_id=o.id AND e.revision=o.revision
                JOIN public.observation_embedding_profile p ON p.id=e.profile_id
                JOIN public.research_image_asset a ON a.id=o.image_asset_id JOIN public.research_source_record r ON r.id=a.research_source_record_id
                WHERE o.status='CONFIRMED_SINGLE_SIGN' AND p.profile_key=? AND p.representation='RAW_VISUAL' AND e.dimension=768
                ORDER BY o.id LIMIT ?
                """, (rs,n) -> {
            try {
                var v = mapper.readValue(rs.getString("vector"),double[].class); ObservationEmbeddingContract.validateVector(v);
                var item = new java.util.LinkedHashMap<String,Object>();
                for (String column : List.of("id","revision","crop_sha256","script_id","image_kind","rights_statement","source_id","source_url")) item.put(column,rs.getObject(column));
                item.put("metadata_assertions",mapper.readTree(rs.getString("metadata_assertions"))); item.put("vector",v); return item;
            } catch (com.fasterxml.jackson.core.JsonProcessingException error) { throw new java.sql.SQLException("Invalid stored JSON",error); }
        }, profileKey,limit);
    }

    private static ResponseStatusException conflict(String message) { return new ResponseStatusException(HttpStatus.CONFLICT,message); }
}
