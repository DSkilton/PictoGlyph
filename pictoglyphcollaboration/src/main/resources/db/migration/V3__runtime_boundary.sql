CREATE FUNCTION collaboration.require_published_observation(target_id bigint, target_revision integer) RETURNS boolean
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, collaboration AS $$
BEGIN
    PERFORM 1 FROM collaboration.published_observation o JOIN collaboration.publication_release r ON r.id=o.release_id
    WHERE o.id=target_id AND o.source_revision=target_revision AND r.status='PUBLISHED' FOR SHARE OF r;
    RETURN FOUND;
END;
$$;
REVOKE ALL ON FUNCTION collaboration.require_published_observation(bigint,integer) FROM PUBLIC;

CREATE FUNCTION collaboration.protect_runtime_account() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF current_user = 'pictoglyph_collaboration_app' THEN
        IF NEW.status IS DISTINCT FROM OLD.status AND NOT (OLD.status='PENDING_EMAIL' AND NEW.status='PENDING_APPROVAL' AND NEW.email_verified_at IS NOT NULL) THEN
            RAISE EXCEPTION 'Runtime cannot approve or reactivate accounts' USING ERRCODE='23514';
        END IF;
        IF NEW.email_verified_at IS DISTINCT FROM OLD.email_verified_at AND NOT (OLD.status='PENDING_EMAIL' AND NEW.status='PENDING_APPROVAL' AND OLD.email_verified_at IS NULL AND NEW.email_verified_at IS NOT NULL) THEN
            RAISE EXCEPTION 'Invalid runtime verification transition' USING ERRCODE='23514';
        END IF;
        IF NEW.password_hash IS DISTINCT FROM OLD.password_hash THEN
            IF OLD.status<>'ACTIVE' OR NEW.auth_version<>OLD.auth_version+1 THEN
                RAISE EXCEPTION 'Invalid password reset' USING ERRCODE='23514';
            END IF;
        ELSIF NEW.auth_version<>OLD.auth_version THEN
            RAISE EXCEPTION 'Invalid runtime session version' USING ERRCODE='23514';
        END IF;
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER runtime_account_boundary BEFORE UPDATE ON collaboration.user_account FOR EACH ROW EXECUTE FUNCTION collaboration.protect_runtime_account();

CREATE FUNCTION collaboration.protect_runtime_role() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF current_user='pictoglyph_collaboration_app' AND NEW.role<>'RESEARCHER' THEN
        RAISE EXCEPTION 'Runtime cannot assign privileged roles' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER runtime_role_boundary BEFORE INSERT ON collaboration.user_role FOR EACH ROW EXECUTE FUNCTION collaboration.protect_runtime_role();

CREATE OR REPLACE FUNCTION collaboration.protect_contribution_identity() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP='DELETE' THEN
        RAISE EXCEPTION 'Contribution cannot be deleted' USING ERRCODE='23514';
    END IF;
    IF (NEW.id,NEW.observation_id,NEW.contributor_id,NEW.field_key,NEW.created_at) IS DISTINCT FROM (OLD.id,OLD.observation_id,OLD.contributor_id,OLD.field_key,OLD.created_at) OR NEW.version<>OLD.version+1 THEN
        RAISE EXCEPTION 'Invalid contribution update' USING ERRCODE='23514';
    END IF;
    IF NOT ((OLD.state='DRAFT' AND NEW.state IN ('DRAFT','SUBMITTED','WITHDRAWN')) OR
            (OLD.state='CHANGES_REQUESTED' AND NEW.state IN ('DRAFT','WITHDRAWN')) OR
            (OLD.state='SUBMITTED' AND NEW.state IN ('ACCEPTED','REJECTED','CHANGES_REQUESTED','DISPUTED','WITHDRAWN'))) THEN
        RAISE EXCEPTION 'Invalid contribution state transition' USING ERRCODE='23514';
    END IF;
    RETURN NEW;
END;
$$;
