CREATE SCHEMA IF NOT EXISTS collaboration;

CREATE TABLE collaboration.institution (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name varchar(255) NOT NULL CHECK (btrim(name) <> ''),
    active boolean NOT NULL DEFAULT false,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE collaboration.institution_domain (
    domain varchar(253) PRIMARY KEY CHECK (domain = lower(domain) AND domain ~ '^[a-z0-9][a-z0-9.-]*[a-z0-9]$' AND position('.' in domain) > 0),
    institution_id bigint NOT NULL REFERENCES collaboration.institution(id),
    approved boolean NOT NULL DEFAULT false,
    approval_evidence varchar(2000) NOT NULL CHECK (btrim(approval_evidence) <> ''),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (domain, institution_id)
);

CREATE TABLE collaboration.user_account (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    email varchar(254) NOT NULL UNIQUE CHECK (email = lower(email) AND email ~ '^[^@[:space:]]+@[^@[:space:]]+$'),
    email_domain varchar(253) NOT NULL,
    institution_id bigint NOT NULL,
    password_hash varchar(255) NOT NULL,
    email_verified_at timestamptz,
    approved_at timestamptz,
    approved_by bigint REFERENCES collaboration.user_account(id),
    status varchar(24) NOT NULL DEFAULT 'PENDING_EMAIL' CHECK (status IN ('PENDING_EMAIL','PENDING_APPROVAL','ACTIVE','SUSPENDED','RETIRED')),
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (email_domain, institution_id) REFERENCES collaboration.institution_domain(domain, institution_id),
    CHECK (email_domain = split_part(email, '@', 2)),
    CHECK (status <> 'ACTIVE' OR (email_verified_at IS NOT NULL AND approved_at IS NOT NULL)),
    CHECK (approved_by IS NULL OR approved_by <> id)
);

CREATE TABLE collaboration.user_role (
    account_id bigint NOT NULL REFERENCES collaboration.user_account(id),
    role varchar(16) NOT NULL CHECK (role IN ('RESEARCHER','REVIEWER','ADMIN')),
    PRIMARY KEY (account_id, role)
);

CREATE TABLE collaboration.researcher_profile (
    account_id bigint PRIMARY KEY REFERENCES collaboration.user_account(id),
    display_name varchar(200) NOT NULL CHECK (btrim(display_name) <> ''),
    orcid varchar(19) CHECK (orcid ~ '^[0-9]{4}-[0-9]{4}-[0-9]{4}-[0-9]{3}[0-9X]$'),
    biography varchar(2000),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE collaboration.specialism (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name varchar(150) NOT NULL UNIQUE CHECK (btrim(name) <> '')
);

CREATE TABLE collaboration.researcher_specialism (
    account_id bigint NOT NULL REFERENCES collaboration.researcher_profile(account_id),
    specialism_id bigint NOT NULL REFERENCES collaboration.specialism(id),
    PRIMARY KEY (account_id, specialism_id)
);

CREATE TABLE collaboration.account_token (
    digest varchar(64) PRIMARY KEY CHECK (digest ~ '^[0-9a-f]{64}$'),
    account_id bigint NOT NULL REFERENCES collaboration.user_account(id),
    purpose varchar(24) NOT NULL CHECK (purpose IN ('VERIFY_EMAIL','RESET_PASSWORD')),
    created_at timestamptz NOT NULL DEFAULT now(),
    expires_at timestamptz NOT NULL,
    consumed_at timestamptz,
    CHECK (expires_at > created_at),
    CHECK (consumed_at IS NULL OR consumed_at >= created_at)
);

CREATE INDEX ix_account_token_account ON collaboration.account_token(account_id, purpose);

CREATE TABLE collaboration.publication_release (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    release_key varchar(100) NOT NULL UNIQUE CHECK (release_key ~ '^[a-z0-9][a-z0-9._-]*$'),
    manifest_sha256 varchar(64) NOT NULL UNIQUE CHECK (manifest_sha256 ~ '^[0-9a-f]{64}$'),
    source_version varchar(255) NOT NULL CHECK (btrim(source_version) <> ''),
    status varchar(16) NOT NULL DEFAULT 'STAGING' CHECK (status IN ('STAGING','PUBLISHED','WITHDRAWN')),
    created_at timestamptz NOT NULL DEFAULT now(),
    published_at timestamptz,
    CHECK ((status = 'STAGING' AND published_at IS NULL) OR (status IN ('PUBLISHED','WITHDRAWN') AND published_at IS NOT NULL))
);

CREATE TABLE collaboration.published_observation (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    release_id bigint NOT NULL REFERENCES collaboration.publication_release(id),
    source_observation_id bigint NOT NULL CHECK (source_observation_id > 0),
    source_revision integer NOT NULL CHECK (source_revision > 0),
    source_sha256 varchar(64) NOT NULL CHECK (source_sha256 ~ '^[0-9a-f]{64}$'),
    crop_sha256 varchar(64) NOT NULL CHECK (crop_sha256 ~ '^[0-9a-f]{64}$'),
    script_key varchar(80),
    script_name varchar(255),
    language_name varchar(255),
    symbol_code varchar(255),
    source_citation varchar(4000) NOT NULL CHECK (btrim(source_citation) <> ''),
    rights_evidence varchar(4000) NOT NULL CHECK (btrim(rights_evidence) <> ''),
    metadata_assertions jsonb NOT NULL CHECK (jsonb_typeof(metadata_assertions) = 'array' AND octet_length(metadata_assertions::text) <= 100000),
    image_png bytea,
    image_sha256 varchar(64) CHECK (image_sha256 ~ '^[0-9a-f]{64}$'),
    image_rights_evidence varchar(4000),
    UNIQUE (release_id, source_observation_id),
    CHECK ((image_png IS NULL AND image_sha256 IS NULL AND image_rights_evidence IS NULL) OR
           (image_png IS NOT NULL AND octet_length(image_png) BETWEEN 1 AND 2000000 AND image_sha256 IS NOT NULL AND image_rights_evidence IS NOT NULL AND btrim(image_rights_evidence) <> ''))
);

CREATE INDEX ix_published_observation_script ON collaboration.published_observation(release_id, script_key, id);

CREATE TABLE collaboration.metadata_contribution (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    observation_id bigint NOT NULL REFERENCES collaboration.published_observation(id),
    contributor_id bigint NOT NULL REFERENCES collaboration.user_account(id),
    field_key varchar(80) NOT NULL CHECK (field_key ~ '^[a-z][a-z0-9_]*$'),
    state varchar(24) NOT NULL DEFAULT 'DRAFT' CHECK (state IN ('DRAFT','SUBMITTED','CHANGES_REQUESTED','ACCEPTED','REJECTED','WITHDRAWN','DISPUTED')),
    version integer NOT NULL DEFAULT 0 CHECK (version >= 0),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (id, contributor_id)
);

CREATE INDEX ix_contribution_owner ON collaboration.metadata_contribution(contributor_id, id);
CREATE INDEX ix_contribution_state ON collaboration.metadata_contribution(state, id);

CREATE TABLE collaboration.contribution_revision (
    contribution_id bigint NOT NULL REFERENCES collaboration.metadata_contribution(id),
    revision integer NOT NULL CHECK (revision > 0),
    proposed_value jsonb NOT NULL CHECK (octet_length(proposed_value::text) <= 20000),
    rationale varchar(8000) NOT NULL CHECK (btrim(rationale) <> ''),
    confidence varchar(16) NOT NULL CHECK (confidence IN ('UNKNOWN','LOW','MODERATE','HIGH')),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (contribution_id, revision)
);

CREATE TABLE collaboration.contribution_evidence (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    contribution_id bigint NOT NULL,
    revision integer NOT NULL,
    citation varchar(4000) NOT NULL CHECK (btrim(citation) <> ''),
    locator varchar(1000),
    FOREIGN KEY (contribution_id, revision) REFERENCES collaboration.contribution_revision(contribution_id, revision)
);

CREATE TABLE collaboration.contribution_review (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    contribution_id bigint NOT NULL,
    revision integer NOT NULL,
    contributor_id bigint NOT NULL,
    reviewer_id bigint NOT NULL REFERENCES collaboration.user_account(id),
    decision varchar(24) NOT NULL CHECK (decision IN ('ACCEPTED','REJECTED','CHANGES_REQUESTED','DISPUTED')),
    reason varchar(8000) NOT NULL CHECK (btrim(reason) <> ''),
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (contribution_id, revision) REFERENCES collaboration.contribution_revision(contribution_id, revision),
    FOREIGN KEY (contribution_id, contributor_id) REFERENCES collaboration.metadata_contribution(id, contributor_id),
    CHECK (reviewer_id <> contributor_id)
);

CREATE TABLE collaboration.audit_event (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    actor_id bigint REFERENCES collaboration.user_account(id),
    event_type varchar(80) NOT NULL CHECK (event_type ~ '^[A-Z][A-Z0-9_]*$'),
    subject_type varchar(80) NOT NULL,
    subject_id bigint,
    details jsonb NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(details) = 'object' AND octet_length(details::text) <= 20000),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE collaboration.synchronization_batch (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    release_id bigint NOT NULL REFERENCES collaboration.publication_release(id),
    manifest_sha256 varchar(64) NOT NULL UNIQUE CHECK (manifest_sha256 ~ '^[0-9a-f]{64}$'),
    direction varchar(16) NOT NULL CHECK (direction IN ('IMPORT','EXPORT')),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE FUNCTION collaboration.reject_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'Append-only record: %', TG_TABLE_NAME USING ERRCODE = '23514';
END;
$$;

CREATE TRIGGER immutable_published_observation BEFORE UPDATE OR DELETE ON collaboration.published_observation FOR EACH ROW EXECUTE FUNCTION collaboration.reject_mutation();
CREATE TRIGGER immutable_contribution_revision BEFORE UPDATE OR DELETE ON collaboration.contribution_revision FOR EACH ROW EXECUTE FUNCTION collaboration.reject_mutation();
CREATE TRIGGER immutable_contribution_evidence BEFORE UPDATE OR DELETE ON collaboration.contribution_evidence FOR EACH ROW EXECUTE FUNCTION collaboration.reject_mutation();
CREATE TRIGGER immutable_contribution_review BEFORE UPDATE OR DELETE ON collaboration.contribution_review FOR EACH ROW EXECUTE FUNCTION collaboration.reject_mutation();
CREATE TRIGGER immutable_audit_event BEFORE UPDATE OR DELETE ON collaboration.audit_event FOR EACH ROW EXECUTE FUNCTION collaboration.reject_mutation();

CREATE FUNCTION collaboration.require_staging_release() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE release_state varchar(16);
BEGIN
    SELECT status INTO release_state FROM collaboration.publication_release WHERE id = NEW.release_id FOR UPDATE;
    IF release_state IS DISTINCT FROM 'STAGING' THEN
        RAISE EXCEPTION 'Release is not staging' USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER published_observation_staging BEFORE INSERT ON collaboration.published_observation FOR EACH ROW EXECUTE FUNCTION collaboration.require_staging_release();

CREATE FUNCTION collaboration.protect_release() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'Release cannot be deleted' USING ERRCODE = '23514';
    END IF;
    IF (NEW.id, NEW.release_key, NEW.manifest_sha256, NEW.source_version, NEW.created_at) IS DISTINCT FROM (OLD.id, OLD.release_key, OLD.manifest_sha256, OLD.source_version, OLD.created_at) THEN
        RAISE EXCEPTION 'Release identity cannot change' USING ERRCODE = '23514';
    END IF;
    IF NOT ((OLD.status = 'STAGING' AND NEW.status = 'PUBLISHED' AND NEW.published_at IS NOT NULL) OR
            (OLD.status = 'PUBLISHED' AND NEW.status = 'WITHDRAWN' AND NEW.published_at = OLD.published_at)) THEN
        RAISE EXCEPTION 'Invalid release transition' USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER publication_release_transition BEFORE UPDATE OR DELETE ON collaboration.publication_release FOR EACH ROW EXECUTE FUNCTION collaboration.protect_release();

CREATE FUNCTION collaboration.protect_contribution_identity() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'Contribution cannot be deleted' USING ERRCODE = '23514';
    END IF;
    IF (NEW.id, NEW.observation_id, NEW.contributor_id, NEW.field_key, NEW.created_at) IS DISTINCT FROM (OLD.id, OLD.observation_id, OLD.contributor_id, OLD.field_key, OLD.created_at) OR NEW.version <> OLD.version + 1 THEN
        RAISE EXCEPTION 'Invalid contribution update' USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER contribution_identity BEFORE UPDATE OR DELETE ON collaboration.metadata_contribution FOR EACH ROW EXECUTE FUNCTION collaboration.protect_contribution_identity();

CREATE FUNCTION collaboration.sequence_contribution_revision() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE expected_revision integer;
DECLARE contribution_state varchar(24);
BEGIN
    SELECT state INTO contribution_state FROM collaboration.metadata_contribution WHERE id = NEW.contribution_id FOR UPDATE;
    IF contribution_state NOT IN ('DRAFT','CHANGES_REQUESTED') THEN
        RAISE EXCEPTION 'Contribution is not editable' USING ERRCODE = '23514';
    END IF;
    SELECT COALESCE(max(revision), 0) + 1 INTO expected_revision FROM collaboration.contribution_revision WHERE contribution_id = NEW.contribution_id;
    IF NEW.revision <> expected_revision THEN
        RAISE EXCEPTION 'Stale contribution revision' USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER contribution_revision_sequence BEFORE INSERT ON collaboration.contribution_revision FOR EACH ROW EXECUTE FUNCTION collaboration.sequence_contribution_revision();
