CREATE TABLE collaboration.account_invitation (
    digest varchar(64) PRIMARY KEY CHECK (digest ~ '^[0-9a-f]{64}$'),
    email varchar(254) NOT NULL CHECK (email = lower(email)),
    delivery_evidence varchar(2000) NOT NULL CHECK (btrim(delivery_evidence) <> ''),
    created_at timestamptz NOT NULL DEFAULT now(),
    expires_at timestamptz NOT NULL CHECK (expires_at > created_at),
    consumed_at timestamptz CHECK (consumed_at IS NULL OR consumed_at >= created_at)
);
CREATE INDEX ix_account_invitation_email ON collaboration.account_invitation(email);
