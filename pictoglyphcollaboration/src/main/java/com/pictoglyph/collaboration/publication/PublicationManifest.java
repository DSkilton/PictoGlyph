package com.pictoglyph.collaboration.publication;

import com.fasterxml.jackson.core.StreamReadFeature;
import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.json.JsonMapper;
import com.pictoglyph.collaboration.catalogue.CatalogueService;
import com.pictoglyph.collaboration.catalogue.FieldPolicy;

import javax.imageio.ImageIO;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.util.Base64;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

public record PublicationManifest(String releaseKey,String sourceVersion,List<Observation> observations) {
    public static final int MAX_BYTES=20_000_000;

    public static PublicationManifest parse(byte[] bytes) throws IOException {
        if (bytes.length==0 || bytes.length>MAX_BYTES) throw new IllegalArgumentException("Manifest size exceeds limit");
        var mapper=JsonMapper.builder().enable(StreamReadFeature.STRICT_DUPLICATE_DETECTION).enable(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES).enable(DeserializationFeature.FAIL_ON_TRAILING_TOKENS).build();
        PublicationManifest manifest=mapper.readValue(bytes,PublicationManifest.class);
        if (manifest==null) throw new IllegalArgumentException("Manifest required");
        manifest.validate();
        return manifest;
    }

    public void validate() throws IOException {
        if (releaseKey==null || !releaseKey.matches("[a-z0-9][a-z0-9._-]{0,99}") || !text(sourceVersion,255) || observations==null || observations.isEmpty() || observations.size()>500) throw new IllegalArgumentException("Invalid release identity or size");
        Set<Long> ids=new HashSet<>();
        for (Observation observation:observations) {
            if (observation==null || !ids.add(observation.sourceObservationId())) throw new IllegalArgumentException("Duplicate or missing source observation");
            observation.validate();
        }
    }

    private static boolean text(String value,int limit) { return value!=null && !value.isBlank() && value.length()<=limit; }
    private static boolean optional(String value,int limit) { return value==null || text(value,limit); }
    private static boolean hash(String value) { return value!=null && value.matches("[a-f0-9]{64}"); }

    public record Observation(long sourceObservationId,int sourceRevision,String sourceSha256,String cropSha256,String scriptKey,String scriptName,String languageName,String symbolCode,String sourceCitation,String rightsEvidence,JsonNode metadataAssertions,Image image) {
        void validate() throws IOException {
            if (sourceObservationId<1 || sourceRevision<1 || !hash(sourceSha256) || !hash(cropSha256) || (scriptKey!=null && !scriptKey.matches("[a-z][a-z0-9_-]{1,79}")) || !optional(scriptName,255) || !optional(languageName,255) || !optional(symbolCode,255) || !text(sourceCitation,4000) || !text(rightsEvidence,4000)) throw new IllegalArgumentException("Invalid observation identity, citation or rights evidence");
            FieldPolicy.validateAssertions(metadataAssertions);
            if (image!=null) image.validatedBytes();
        }
    }

    public record Image(String sha256,String rightsEvidence,String dataBase64) {
        public byte[] validatedBytes() throws IOException {
            if (!hash(sha256) || !text(rightsEvidence,4000) || dataBase64==null || dataBase64.length()>2_666_668) throw new IllegalArgumentException("Invalid published image");
            byte[] bytes=Base64.getDecoder().decode(dataBase64);
            if (bytes.length==0 || bytes.length>2_000_000 || !CatalogueService.sha256(bytes).equals(sha256)) throw new IllegalArgumentException("Published image checksum or size mismatch");
            try (var input=ImageIO.createImageInputStream(new ByteArrayInputStream(bytes))) {
                if (input==null) throw new IllegalArgumentException("Unreadable PNG");
                var readers=ImageIO.getImageReaders(input);
                if (!readers.hasNext()) throw new IllegalArgumentException("Unreadable PNG");
                var reader=readers.next();
                try {
                    if (!reader.getFormatName().equalsIgnoreCase("png")) throw new IllegalArgumentException("Only PNG thumbnails permitted");
                    reader.setInput(input,true,true);
                    if ((long)reader.getWidth(0)*reader.getHeight(0)>4_000_000 || reader.read(0)==null) throw new IllegalArgumentException("Invalid thumbnail geometry");
                } finally { reader.dispose(); }
            }
            return bytes;
        }
    }
}
