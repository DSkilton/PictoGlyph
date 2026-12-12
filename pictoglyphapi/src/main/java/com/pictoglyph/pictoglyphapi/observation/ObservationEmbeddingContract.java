package com.pictoglyph.pictoglyphapi.observation;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;

public final class ObservationEmbeddingContract {
    public static final int DIMENSION = 768;
    public static final String MODEL = "google/siglip2-base-patch16-naflex";
    public static final String REVISION = "b53b807d3a2d5e2b3911292f2d69e5341cdc064c";
    private ObservationEmbeddingContract() {}

    public record Profile(String profileKey, String modelName, String modelRevision, String representation, int dimension, String configurationJson, String configurationSha256) {}
    public record Encoded(Profile profile, String cropSha256, double[] vector) {}

    public static String sha(byte[] data) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(data));
        } catch (NoSuchAlgorithmException error) {
            throw new IllegalStateException(error);
        }
    }

    public static void validateProfile(Profile profile, ObjectMapper mapper) {
        if (profile == null || !MODEL.equals(profile.modelName()) || !REVISION.equals(profile.modelRevision()) || !"RAW_VISUAL".equals(profile.representation()) || profile.dimension() != DIMENSION || profile.configurationJson() == null || profile.configurationJson().length() > 16000) {
            throw new IllegalArgumentException("Unsupported embedding profile");
        }
        String checksum = sha(profile.configurationJson().getBytes(StandardCharsets.UTF_8));
        if (!checksum.equals(profile.configurationSha256()) || !("siglip2-rgb-" + checksum).equals(profile.profileKey())) throw new IllegalArgumentException("Profile checksum mismatch");
        try {
            JsonNode config = mapper.readTree(profile.configurationJson());
            if (!config.isObject() || !MODEL.equals(config.path("model").asText()) || !REVISION.equals(config.path("revision").asText()) || !"RAW_VISUAL".equals(config.path("representation").asText()) || config.path("dimension").asInt() != DIMENSION || !"RGB".equals(config.path("input").asText()) || !"CHW".equals(config.path("layout").asText()) || !"l2".equals(config.path("normalization").asText()) || !config.path("encoderSha256").asText().matches("[0-9a-f]{64}") || !config.path("runtime").isObject()) {
                throw new IllegalArgumentException("Unsupported embedding configuration");
            }
            String device = config.path("device").asText();
            String dtype = config.path("dtype").asText();
            if (!(device.equals("cpu") && dtype.equals("float32") || device.equals("cuda") && dtype.equals("float16"))) throw new IllegalArgumentException("Unsupported precision");
        } catch (com.fasterxml.jackson.core.JsonProcessingException error) {
            throw new IllegalArgumentException("Invalid configuration JSON", error);
        }
    }

    public static void validateVector(double[] vector) {
        if (vector == null || vector.length != DIMENSION) throw new IllegalArgumentException("Invalid embedding dimension");
        double norm = 0;
        for (double value : vector) {
            if (!Double.isFinite(value)) throw new IllegalArgumentException("Non-finite embedding");
            norm += value * value;
        }
        if (Math.abs(Math.sqrt(norm) - 1) > 1e-3) throw new IllegalArgumentException("Expected normalized embedding");
    }

    public static double cosine(double[] a, double[] b) {
        validateVector(a);
        validateVector(b);
        double dot = 0, aa = 0, bb = 0;
        for (int i = 0; i < DIMENSION; i++) {
            dot += a[i] * b[i];
            aa += a[i] * a[i];
            bb += b[i] * b[i];
        }
        return Math.max(-1, Math.min(1, dot / Math.sqrt(aa * bb)));
    }
}
