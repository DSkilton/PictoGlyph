package com.pictoglyph.pictoglyphapi.observation;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.web.server.ResponseStatusException;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;

@Service
public class ObservationEmbeddingService {
    private final ObservationService observations;
    private final ObservationEmbeddingRepository embeddings;
    private final ObservationEmbeddingClient client;
    private final ObjectMapper mapper;

    public ObservationEmbeddingService(ObservationService observations, ObservationEmbeddingRepository embeddings, ObservationEmbeddingClient client, ObjectMapper mapper) {
        this.observations=observations;
        this.embeddings=embeddings;
        this.client=client;
        this.mapper=mapper;
    }

    public record Match(long observationId,int revision,Long scriptId,String cropSha256,String sourceId,String imageKind,String rightsStatement,String sourceUrl,double cosine) {}
    public record Similarity(long observationId,int revision,String profileKey,int compared,int uniqueMatches,List<Match> matches,String interpretation,boolean trainingApproved) {}

    private InscriptionObservation confirmed(long id,int revision) {
        InscriptionObservation observation=observations.current(id);
        if (observation.revision()!=revision || observation.status()!=ObservationStatus.CONFIRMED_SINGLE_SIGN) throw new ResponseStatusException(HttpStatus.CONFLICT,"Current confirmed single-sign revision required");
        return observation;
    }

    public ObservationEmbeddingRepository.Persisted generate(long id,int revision,boolean localResearchAllowed) {
        if (!localResearchAllowed) throw new ResponseStatusException(HttpStatus.UNPROCESSABLE_ENTITY,"Confirm permission for local research processing first");
        InscriptionObservation observation=confirmed(id,revision);
        ObservationEmbeddingContract.Profile profile=client.profile();
        try { ObservationEmbeddingContract.validateProfile(profile,mapper); }
        catch (IllegalArgumentException error) { throw new ResponseStatusException(HttpStatus.BAD_GATEWAY,"Incompatible ML profile",error); }
        var existing=embeddings.find(id,revision,profile.profileKey());
        if (existing.isPresent()) {
            confirmed(id,revision);
            return new ObservationEmbeddingRepository.Persisted(existing.get(),false);
        }
        byte[] png=observations.crop(id,revision);
        if (!observation.cropSha256().equals(ObservationEmbeddingContract.sha(png))) throw new ResponseStatusException(HttpStatus.CONFLICT,"Stored crop checksum mismatch");
        var encoded=client.encode(observation.cropSha256(),png);
        if (!profile.equals(encoded.profile()) || !observation.cropSha256().equals(encoded.cropSha256())) throw new ResponseStatusException(HttpStatus.BAD_GATEWAY,"ML response profile or crop mismatch");
        try { ObservationEmbeddingContract.validateVector(encoded.vector()); }
        catch (IllegalArgumentException error) { throw new ResponseStatusException(HttpStatus.BAD_GATEWAY,"Invalid ML vector",error); }
        return embeddings.persist(id,revision,observation.cropSha256(),profile,encoded.vector());
    }

    public List<ObservationEmbeddingRepository.Stored> list(long id,int revision) {
        if (observations.history(id).stream().noneMatch(r->r.revision()==revision)) throw new ResponseStatusException(HttpStatus.NOT_FOUND,"Revision missing");
        return embeddings.list(id,revision);
    }

    public Similarity similar(long id,int revision,String key,int limit) {
        if (key==null || !key.matches("siglip2-rgb-[0-9a-f]{64}") || limit<1 || limit>100) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Invalid profile or limit");
        InscriptionObservation observation=confirmed(id,revision);
        double[] query=embeddings.vector(id,revision,key).orElseThrow(()->new ResponseStatusException(HttpStatus.NOT_FOUND,"No embedding for selected profile"));
        var candidates=embeddings.candidates(id,key,observation.cropSha256());
        if (candidates.size()>5000) throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE,"Gallery exceeds bounded exact-search capacity");
        List<Match> ranked=candidates.stream().map(c->new Match(c.observationId(),c.revision(),c.scriptId(),c.cropSha256(),c.sourceId(),c.imageKind(),c.rightsStatement(),c.sourceUrl(),ObservationEmbeddingContract.cosine(query,c.vector())))
                .sorted(Comparator.comparingDouble(Match::cosine).reversed().thenComparingLong(Match::observationId)).toList();
        HashSet<String> seen=new HashSet<>();
        List<Match> unique=ranked.stream().filter(m->seen.add(m.cropSha256())).toList();
        confirmed(id,revision);
        return new Similarity(id,revision,key,candidates.size(),unique.size(),unique.stream().limit(limit).toList(),"Visual similarity only; not identity, language, historical relationship or calibrated probability",false);
    }
}
