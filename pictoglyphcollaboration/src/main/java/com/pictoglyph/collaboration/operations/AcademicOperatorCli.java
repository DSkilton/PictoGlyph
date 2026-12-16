package com.pictoglyph.collaboration.operations;

import com.pictoglyph.collaboration.identity.AcademicEmail;
import com.pictoglyph.collaboration.identity.VerificationToken;
import java.sql.Connection;
import java.sql.DriverManager;
import java.util.Locale;

public final class AcademicOperatorCli {
    private AcademicOperatorCli() {}

    public static void main(String[] args) throws Exception {
        if (args.length==0 || args[0].equals("help")) {
            System.out.println("Commands: institution-add <name> <exact-domain> <approval-evidence>; invitation-issue <exact-email> <mailbox-delivery-evidence>; accounts-pending; account-approve <id>; account-suspend <id>; reviewer-add <id>; reviewer-remove <id>; specialism-add <name>; domain-disable <exact-domain>");
            return;
        }
        try(var connection=DriverManager.getConnection(OperationSecrets.required("COLLAB_OPERATOR_DB_URL"),OperationSecrets.required("COLLAB_OPERATOR_DB_USER"),OperationSecrets.required("COLLAB_OPERATOR_DB_PASSWORD"))) {
            OperationSecrets.requireDatabase(connection);
            connection.setAutoCommit(false);
            try {
                switch(args[0]) {
                    case "institution-add" -> {length(args,4);institution(connection,args[1],args[2],args[3]);}
                    case "invitation-issue" -> {length(args,3);invite(connection,args[1],args[2]);}
                    case "accounts-pending" -> {length(args,1);pending(connection);}
                    case "account-approve" -> {length(args,2);account(connection,Long.parseLong(args[1]),true);}
                    case "account-suspend" -> {length(args,2);account(connection,Long.parseLong(args[1]),false);}
                    case "reviewer-add" -> {length(args,2);reviewer(connection,Long.parseLong(args[1]),true);}
                    case "reviewer-remove" -> {length(args,2);reviewer(connection,Long.parseLong(args[1]),false);}
                    case "specialism-add" -> {length(args,2);specialism(connection,args[1]);}
                    case "domain-disable" -> {length(args,2);disableDomain(connection,args[1]);}
                    default -> throw new IllegalArgumentException("Unknown operator command");
                }
                connection.commit();
            } catch(Exception error){connection.rollback();throw error;}
        }
    }

    private static void institution(Connection c,String name,String rawDomain,String evidence)throws Exception {
        String domain=rawDomain.strip().toLowerCase(Locale.ROOT);
        if (!AcademicEmail.validDomain(domain) || name.isBlank() || name.length()>255 || evidence.isBlank() || evidence.length()>2000) throw new IllegalArgumentException("Institution, exact approved domain and evidence required");
        long id;
        try(var s=c.prepareStatement("INSERT INTO collaboration.institution(name,active) VALUES (?,true) RETURNING id")) {
            s.setString(1,name);try(var r=s.executeQuery()){r.next();id=r.getLong(1);}
        }
        try(var s=c.prepareStatement("INSERT INTO collaboration.institution_domain(domain,institution_id,approved,approval_evidence) VALUES (?,?,true,?)")) {
            s.setString(1,domain);s.setLong(2,id);s.setString(3,evidence);s.executeUpdate();
        }
        audit(c,"INSTITUTION_APPROVED","INSTITUTION",id);
        System.out.println("Institution approved: "+id);
    }

    private static void invite(Connection c,String address,String evidence)throws Exception {
        AcademicEmail email=AcademicEmail.parse(address);
        if(evidence.isBlank()||evidence.length()>2000)throw new IllegalArgumentException("Record the independent mailbox delivery plan");
        String token=VerificationToken.generate();
        try(var s=c.prepareStatement("""
                INSERT INTO collaboration.account_invitation(digest,email,delivery_evidence,expires_at)
                SELECT ?,?, ?,now()+interval '30 minutes' FROM collaboration.institution_domain d
                JOIN collaboration.institution i ON i.id=d.institution_id
                WHERE d.domain=? AND d.approved AND i.active
                AND NOT EXISTS(SELECT 1 FROM collaboration.user_account WHERE email=?)
                """)){
            s.setString(1,VerificationToken.digest(token));s.setString(2,email.address());s.setString(3,evidence);s.setString(4,email.domain());s.setString(5,email.address());
            if(s.executeUpdate()!=1)throw new IllegalArgumentException("Account or institutional domain unavailable");
        }
        try(var s=c.prepareStatement("UPDATE collaboration.account_invitation SET consumed_at=now() WHERE email=? AND digest<>? AND consumed_at IS NULL")){
            s.setString(1,email.address());s.setString(2,VerificationToken.digest(token));s.executeUpdate();
        }
        System.out.println("Deliver this single-use invitation only to the exact academic mailbox: "+email.address());
        System.out.println(token);
    }

    private static void pending(Connection c)throws Exception {
        try(var s=c.createStatement();var r=s.executeQuery("SELECT a.id,a.email,p.display_name,i.name FROM collaboration.user_account a JOIN collaboration.researcher_profile p ON p.account_id=a.id JOIN collaboration.institution i ON i.id=a.institution_id WHERE a.status='PENDING_APPROVAL' ORDER BY a.id LIMIT 500")) {
            while(r.next())System.out.printf("%d\t%s\t%s\t%s%n",r.getLong(1),r.getString(2),r.getString(3),r.getString(4));
        }
    }

    private static void account(Connection c,long id,boolean approve)throws Exception {
        String sql=approve?"""
                UPDATE collaboration.user_account a SET status='ACTIVE',approved_at=now(),approved_by=NULL,auth_version=auth_version+1
                FROM collaboration.institution_domain d,collaboration.institution i
                WHERE a.id=? AND a.status='PENDING_APPROVAL' AND a.email_verified_at IS NOT NULL
                AND d.domain=a.email_domain AND d.institution_id=a.institution_id AND d.approved AND i.id=a.institution_id AND i.active
                """:"UPDATE collaboration.user_account SET status='SUSPENDED',auth_version=auth_version+1 WHERE id=? AND status<>'RETIRED' AND status<>'SUSPENDED'";
        try(var s=c.prepareStatement(sql)){s.setLong(1,id);if(s.executeUpdate()!=1)throw new IllegalArgumentException("Account not eligible for operation");}
        audit(c,approve?"ACCOUNT_APPROVED":"ACCOUNT_SUSPENDED","ACCOUNT",id);
        System.out.println("Account operation completed: "+id);
    }

    private static void reviewer(Connection c,long id,boolean add)throws Exception {
        String sql=add?"INSERT INTO collaboration.user_role(account_id,role) SELECT id,'REVIEWER' FROM collaboration.user_account WHERE id=? AND status='ACTIVE' ON CONFLICT DO NOTHING":"DELETE FROM collaboration.user_role WHERE account_id=? AND role='REVIEWER'";
        try(var s=c.prepareStatement(sql)){s.setLong(1,id);if(s.executeUpdate()!=1)throw new IllegalArgumentException("Reviewer change not applied");}
        audit(c,add?"REVIEWER_ASSIGNED":"REVIEWER_REMOVED","ACCOUNT",id);
        System.out.println("Reviewer role operation completed: "+id);
    }

    private static void specialism(Connection c,String name)throws Exception {
        if(name.isBlank()||name.length()>150)throw new IllegalArgumentException("Invalid specialism");
        try(var s=c.prepareStatement("INSERT INTO collaboration.specialism(name) VALUES (?) RETURNING id")) {
            s.setString(1,name);try(var r=s.executeQuery()){r.next();audit(c,"SPECIALISM_CREATED","SPECIALISM",r.getLong(1));}
        }
    }

    private static void disableDomain(Connection c,String raw)throws Exception {
        String domain=raw.strip().toLowerCase(Locale.ROOT);
        if(!AcademicEmail.validDomain(domain))throw new IllegalArgumentException("Invalid exact domain");
        try(var s=c.prepareStatement("UPDATE collaboration.institution_domain SET approved=false WHERE domain=? AND approved RETURNING institution_id")){
            s.setString(1,domain);try(var r=s.executeQuery()){if(!r.next())throw new IllegalArgumentException("Domain not approved");audit(c,"DOMAIN_DISABLED","INSTITUTION",r.getLong(1));}
        }
    }

    private static void audit(Connection c,String event,String type,long id)throws Exception {
        try(var s=c.prepareStatement("INSERT INTO collaboration.audit_event(event_type,subject_type,subject_id,details) VALUES (?,?,?,jsonb_build_object('channel','local-operator'))")){
            s.setString(1,event);s.setString(2,type);s.setLong(3,id);s.executeUpdate();
        }
    }
    private static void length(String[] args,int expected){if(args.length!=expected)throw new IllegalArgumentException("Incorrect number of command arguments");}
}
