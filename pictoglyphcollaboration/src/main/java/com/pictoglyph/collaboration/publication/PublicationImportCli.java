package com.pictoglyph.collaboration.publication;

import com.pictoglyph.collaboration.catalogue.CatalogueService;

import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.SQLException;

public final class PublicationImportCli {
    private PublicationImportCli() {}

    public static void main(String[] args) throws Exception {
        if (args.length!=3 || !(args[0].equals("validate") || args[0].equals("import")) || !args[2].matches("[a-f0-9]{64}")) throw new IllegalArgumentException("Usage: validate|import manifest.json expected-sha256");
        Path path=Path.of(args[1]);
        if (!Files.isRegularFile(path) || Files.size(path)>PublicationManifest.MAX_BYTES) throw new IllegalArgumentException("Invalid manifest file");
        byte[] bytes=Files.readAllBytes(path);
        if (!CatalogueService.sha256(bytes).equals(args[2])) throw new IllegalArgumentException("Manifest SHA-256 mismatch");
        PublicationManifest manifest=PublicationManifest.parse(bytes);
        if (args[0].equals("validate")) {
            System.out.println("Validated " + manifest.observations().size() + " observation(s); no database writes");
            return;
        }
        try (Connection connection=DriverManager.getConnection(required("COLLAB_PUBLISH_DB_URL"),required("COLLAB_PUBLISH_DB_USER"),required("COLLAB_PUBLISH_DB_PASSWORD"))) {
            requireCollaborationDatabase(connection);
            connection.setAutoCommit(false);
            try {
                importRelease(connection,manifest,args[2]);
                connection.commit();
                System.out.println("Published " + manifest.observations().size() + " observation(s) to isolated collaboration database");
            } catch (Exception e) {
                connection.rollback();
                throw e;
            }
        }
    }

    static void requireCollaborationDatabase(Connection connection) throws SQLException {
        try (var statement=connection.createStatement();var result=statement.executeQuery("SELECT current_database()")) {
            if (!result.next() || !result.getString(1).equals("pictoglyph_collaboration")) throw new IllegalArgumentException("Refusing to use a database other than pictoglyph_collaboration");
        }
    }

    static String required(String name) {
        String value=System.getenv(name);
        if (value==null || value.isBlank()) throw new IllegalArgumentException("Missing environment variable "+name);
        return value;
    }

    static void importRelease(Connection connection,PublicationManifest manifest,String digest) throws Exception {
        long release;
        try (var statement=connection.prepareStatement("INSERT INTO collaboration.publication_release(release_key,manifest_sha256,source_version) VALUES (?,?,?) RETURNING id")) {
            statement.setString(1,manifest.releaseKey());
            statement.setString(2,digest);
            statement.setString(3,manifest.sourceVersion());
            try(var result=statement.executeQuery()) {
                if (!result.next()) throw new SQLException("Release not created");
                release=result.getLong(1);
            }
        }
        try (var statement=connection.prepareStatement("""
                INSERT INTO collaboration.published_observation(release_id,source_observation_id,source_revision,source_sha256,crop_sha256,script_key,script_name,language_name,symbol_code,source_citation,rights_evidence,metadata_assertions,image_png,image_sha256,image_rights_evidence)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,CAST(? AS jsonb),?,?,?)
                """)) {
            for (var observation:manifest.observations()) {
                var image=observation.image();
                statement.setLong(1,release);
                statement.setLong(2,observation.sourceObservationId());
                statement.setInt(3,observation.sourceRevision());
                statement.setString(4,observation.sourceSha256());
                statement.setString(5,observation.cropSha256());
                statement.setString(6,observation.scriptKey());
                statement.setString(7,observation.scriptName());
                statement.setString(8,observation.languageName());
                statement.setString(9,observation.symbolCode());
                statement.setString(10,observation.sourceCitation());
                statement.setString(11,observation.rightsEvidence());
                statement.setString(12,observation.metadataAssertions().toString());
                statement.setBytes(13,image==null?null:image.validatedBytes());
                statement.setString(14,image==null?null:image.sha256());
                statement.setString(15,image==null?null:image.rightsEvidence());
                statement.executeUpdate();
            }
        }
        try (var statement=connection.prepareStatement("UPDATE collaboration.publication_release SET status='PUBLISHED',published_at=now() WHERE id=? AND status='STAGING'")) {
            statement.setLong(1,release);
            if (statement.executeUpdate()!=1) throw new SQLException("Release sealing failed");
        }
        try (var statement=connection.prepareStatement("INSERT INTO collaboration.synchronization_batch(release_id,manifest_sha256,direction) VALUES (?,?,'IMPORT')")) {
            statement.setLong(1,release);
            statement.setString(2,digest);
            statement.executeUpdate();
        }
    }
}
