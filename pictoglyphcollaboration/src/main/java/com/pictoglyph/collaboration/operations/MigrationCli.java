package com.pictoglyph.collaboration.operations;

import org.flywaydb.core.Flyway;

import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.SQLException;
import java.util.List;

public final class MigrationCli {
    private static final String APP="pictoglyph_collaboration_app", PUBLISHER="pictoglyph_collaboration_publisher", EXPORTER="pictoglyph_collaboration_exporter", OPERATOR="pictoglyph_collaboration_operator";
    private MigrationCli() {}

    public static void main(String[] args) throws Exception {
        String url=OperationSecrets.required("COLLAB_BOOTSTRAP_DB_URL");
        String user=OperationSecrets.required("COLLAB_BOOTSTRAP_DB_USER");
        String password=OperationSecrets.required("COLLAB_BOOTSTRAP_DB_PASSWORD");
        try(var connection=DriverManager.getConnection(url,user,password)) {
            OperationSecrets.requireDatabase(connection);
        }
        Flyway.configure().dataSource(url,user,password).defaultSchema("collaboration").schemas("collaboration").cleanDisabled(true).load().migrate();
        try(var connection=DriverManager.getConnection(url,user,password)) {
            OperationSecrets.requireDatabase(connection);
            connection.setAutoCommit(false);
            try {
                role(connection,APP,OperationSecrets.required("COLLAB_RUNTIME_PASSWORD"));
                role(connection,PUBLISHER,OperationSecrets.required("COLLAB_PUBLISHER_PASSWORD"));
                role(connection,EXPORTER,OperationSecrets.required("COLLAB_EXPORTER_PASSWORD"));
                role(connection,OPERATOR,OperationSecrets.required("COLLAB_OPERATOR_PASSWORD"));
                grants(connection);
                connection.commit();
            } catch(Exception error) { connection.rollback(); throw error; }
        }
        System.out.println("Collaboration schema migrated; restricted runtime and operator roles provisioned");
    }

    private static void role(Connection connection,String name,String password) throws SQLException {
        if (password.length()<32) throw new IllegalArgumentException("Use a generated database role password of at least 32 characters");
        boolean exists;
        try(var statement=connection.prepareStatement("SELECT EXISTS(SELECT 1 FROM pg_roles WHERE rolname=?)")) {
            statement.setString(1,name);
            try(var result=statement.executeQuery()){result.next();exists=result.getBoolean(1);}
        }
        if (exists) {
            try(var statement=connection.prepareStatement("SELECT EXISTS(SELECT 1 FROM pg_auth_members m JOIN pg_roles r ON r.oid=m.member WHERE r.rolname=?)")) {
                statement.setString(1,name);
                try(var result=statement.executeQuery()){result.next();if(result.getBoolean(1))throw new IllegalStateException("Unexpected role membership; use a dedicated database cluster");}
            }
        }
        String sql;
        try(var statement=connection.prepareStatement("SELECT format(?,CAST(? AS text),CAST(? AS text))")) {
            statement.setString(1,(exists?"ALTER ROLE":"CREATE ROLE")+" %I WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS PASSWORD %L");
            statement.setString(2,name);
            statement.setString(3,password);
            try(var result=statement.executeQuery()){result.next();sql=result.getString(1);}
        }
        try(var statement=connection.createStatement()){statement.execute(sql);}
        catch(SQLException error){throw new SQLException("Role provisioning failed; inspect private database configuration",error.getSQLState());}
    }

    private static void grants(Connection connection) throws SQLException {
        String roles=String.join(",",APP,PUBLISHER,EXPORTER,OPERATOR);
        try(var s=connection.createStatement()) {
            s.execute("REVOKE CONNECT ON DATABASE pictoglyph_collaboration FROM PUBLIC");
            s.execute("GRANT CONNECT ON DATABASE pictoglyph_collaboration TO "+roles);
            s.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC");
            s.execute("REVOKE ALL ON SCHEMA collaboration FROM PUBLIC");
            s.execute("REVOKE ALL ON ALL TABLES IN SCHEMA collaboration FROM "+roles);
            s.execute("REVOKE ALL ON ALL SEQUENCES IN SCHEMA collaboration FROM "+roles);
            s.execute("GRANT USAGE ON SCHEMA collaboration TO "+roles);
            s.execute("GRANT USAGE,SELECT ON ALL SEQUENCES IN SCHEMA collaboration TO "+APP+","+PUBLISHER+","+OPERATOR);
            s.execute("GRANT SELECT ON collaboration.institution,collaboration.institution_domain,collaboration.user_account,collaboration.user_role,collaboration.researcher_profile,collaboration.specialism,collaboration.researcher_specialism,collaboration.account_token,collaboration.publication_release,collaboration.published_observation,collaboration.metadata_contribution,collaboration.contribution_revision,collaboration.contribution_evidence,collaboration.contribution_review TO "+APP);
            s.execute("GRANT INSERT(email,email_domain,institution_id,password_hash),UPDATE(password_hash,email_verified_at,status,auth_version) ON collaboration.user_account TO "+APP);
            s.execute("GRANT INSERT ON collaboration.user_role,collaboration.researcher_profile,collaboration.account_token,collaboration.researcher_specialism,collaboration.contribution_revision,collaboration.contribution_evidence,collaboration.contribution_review,collaboration.audit_event TO "+APP);
            s.execute("GRANT UPDATE(display_name,orcid,biography,updated_at) ON collaboration.researcher_profile TO "+APP);
            s.execute("GRANT UPDATE(consumed_at) ON collaboration.account_token TO "+APP);
            s.execute("GRANT SELECT,UPDATE(consumed_at) ON collaboration.account_invitation TO "+APP);
            s.execute("GRANT SELECT,INSERT,UPDATE(consumed_at) ON collaboration.account_invitation TO "+OPERATOR);
            s.execute("GRANT DELETE ON collaboration.researcher_specialism TO "+APP);
            s.execute("GRANT INSERT(observation_id,contributor_id,field_key),UPDATE(state,version) ON collaboration.metadata_contribution TO "+APP);
            s.execute("GRANT EXECUTE ON FUNCTION collaboration.require_published_observation(bigint,integer) TO "+APP);
            s.execute("GRANT SELECT ON collaboration.publication_release,collaboration.published_observation,collaboration.synchronization_batch TO "+PUBLISHER);
            s.execute("GRANT INSERT(release_key,manifest_sha256,source_version),UPDATE(status,published_at) ON collaboration.publication_release TO "+PUBLISHER);
            s.execute("GRANT INSERT ON collaboration.published_observation,collaboration.synchronization_batch TO "+PUBLISHER);
            s.execute("GRANT SELECT ON collaboration.publication_release,collaboration.published_observation,collaboration.metadata_contribution,collaboration.contribution_revision,collaboration.contribution_evidence,collaboration.contribution_review TO "+EXPORTER);
            s.execute("GRANT SELECT ON collaboration.institution,collaboration.institution_domain,collaboration.user_account,collaboration.user_role,collaboration.researcher_profile,collaboration.specialism TO "+OPERATOR);
            s.execute("GRANT INSERT ON collaboration.institution,collaboration.institution_domain,collaboration.specialism,collaboration.user_role,collaboration.audit_event TO "+OPERATOR);
            s.execute("GRANT UPDATE(active) ON collaboration.institution TO "+OPERATOR);
            s.execute("GRANT UPDATE(approved,approval_evidence) ON collaboration.institution_domain TO "+OPERATOR);
            s.execute("GRANT UPDATE(status,approved_at,approved_by,auth_version) ON collaboration.user_account TO "+OPERATOR);
            s.execute("GRANT DELETE ON collaboration.user_role TO "+OPERATOR);
        }
    }
}
