package com.pictoglyph.collaboration.publication;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.pictoglyph.collaboration.catalogue.CatalogueService;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.sql.DriverManager;
import java.time.Instant;

public final class ContributionExportCli {
    private ContributionExportCli() {}

    public static void main(String[] args) throws Exception {
        if (args.length!=2 || !args[0].matches("[a-z0-9][a-z0-9._-]{0,99}")) throw new IllegalArgumentException("Usage: release-key output.json");
        var mapper=new ObjectMapper();
        var manifest=mapper.createObjectNode();
        manifest.put("schemaVersion",1);
        manifest.put("releaseKey",args[0]);
        manifest.put("exportedAt",Instant.now().toString());
        var contributions=manifest.putArray("contributions");
        try (var connection=DriverManager.getConnection(PublicationImportCli.required("COLLAB_EXPORT_DB_URL"),PublicationImportCli.required("COLLAB_EXPORT_DB_USER"),PublicationImportCli.required("COLLAB_EXPORT_DB_PASSWORD"))) {
            PublicationImportCli.requireCollaborationDatabase(connection);
            connection.setReadOnly(true);
            connection.setAutoCommit(false);
            connection.setTransactionIsolation(java.sql.Connection.TRANSACTION_REPEATABLE_READ);
            try (var statement=connection.prepareStatement("SELECT manifest_sha256 FROM collaboration.publication_release WHERE release_key=? AND status='PUBLISHED'")) {
                statement.setString(1,args[0]);
                try (var result=statement.executeQuery()) {
                    if (!result.next()) throw new IllegalArgumentException("Publication release unavailable");
                    manifest.put("publicationManifestSha256",result.getString(1));
                }
            }
            try (var statement=connection.prepareStatement("""
                    SELECT jsonb_build_object('contributionId',c.id,'contributorId',c.contributor_id,'sourceObservationId',o.source_observation_id,
                           'sourceRevision',o.source_revision,'sourceSha256',o.source_sha256,'cropSha256',o.crop_sha256,'field',c.field_key,
                           'revision',v.revision,'proposedValue',v.proposed_value,'rationale',v.rationale,'confidence',v.confidence,
                           'citations',COALESCE((SELECT jsonb_agg(jsonb_build_object('citation',e.citation,'locator',e.locator) ORDER BY e.id) FROM collaboration.contribution_evidence e WHERE e.contribution_id=c.id AND e.revision=v.revision),'[]'::jsonb),
                           'review',jsonb_build_object('reviewerId',q.reviewer_id,'decision',q.decision,'reason',q.reason,'createdAt',q.created_at))
                    FROM collaboration.metadata_contribution c JOIN collaboration.published_observation o ON o.id=c.observation_id
                    JOIN collaboration.publication_release r ON r.id=o.release_id
                    JOIN LATERAL (SELECT * FROM collaboration.contribution_revision WHERE contribution_id=c.id ORDER BY revision DESC LIMIT 1) v ON true
                    JOIN LATERAL (SELECT * FROM collaboration.contribution_review WHERE contribution_id=c.id AND revision=v.revision ORDER BY id DESC LIMIT 1) q ON true
                    WHERE r.release_key=? AND r.status='PUBLISHED' AND c.state='ACCEPTED' AND q.decision='ACCEPTED'
                    ORDER BY c.id LIMIT 10001
                    """)) {
                statement.setString(1,args[0]);
                try (var result=statement.executeQuery()) {
                    while (result.next()) {
                        if (contributions.size()>=10000) throw new IllegalArgumentException("Export exceeds batch limit");
                        contributions.add(mapper.readTree(result.getString(1)));
                    }
                }
            }
            connection.commit();
        }
        byte[] bytes=mapper.writerWithDefaultPrettyPrinter().writeValueAsBytes(manifest);
        Files.write(Path.of(args[1]),bytes,StandardOpenOption.CREATE_NEW,StandardOpenOption.WRITE);
        System.out.println("Export SHA-256: "+CatalogueService.sha256(bytes));
    }
}
