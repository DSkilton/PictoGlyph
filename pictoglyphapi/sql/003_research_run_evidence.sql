BEGIN;
CREATE TABLE IF NOT EXISTS public.pg_research_run (
  run_sha256 varchar(64) PRIMARY KEY CHECK (run_sha256 ~ '^[0-9a-f]{64}$'),
  run_kind text NOT NULL,
  summary jsonb NOT NULL,
  manifest jsonb NOT NULL,
  created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS public.pg_research_artifact (
  run_sha256 varchar(64) NOT NULL REFERENCES public.pg_research_run(run_sha256),
  relative_path text NOT NULL,
  sha256 varchar(64) NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
  byte_length bigint NOT NULL CHECK (byte_length >= 0),
  content bytea NOT NULL CHECK (octet_length(content) = byte_length),
  PRIMARY KEY (run_sha256, relative_path)
);
CREATE TABLE IF NOT EXISTS public.pg_research_learned_vector (
  run_sha256 varchar(64) NOT NULL REFERENCES public.pg_research_run(run_sha256),
  arm_seed text NOT NULL,
  observation_id bigint NOT NULL,
  revision integer NOT NULL,
  partition text NOT NULL CHECK (partition IN ('reference','validation','test')),
  dimension integer NOT NULL CHECK (dimension BETWEEN 1 AND 4096),
  vector real[] NOT NULL CHECK (cardinality(vector) = dimension),
  PRIMARY KEY (run_sha256,arm_seed,observation_id,revision),
  FOREIGN KEY (observation_id,revision) REFERENCES public.observation_revision(observation_id,revision)
);
CREATE OR REPLACE FUNCTION public.pg_research_evidence_immutable() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'Research evidence is append-only'; END; $$;
CREATE TRIGGER pg_run_immutable BEFORE UPDATE OR DELETE ON public.pg_research_run FOR EACH ROW EXECUTE FUNCTION public.pg_research_evidence_immutable();
CREATE TRIGGER pg_artifact_immutable BEFORE UPDATE OR DELETE ON public.pg_research_artifact FOR EACH ROW EXECUTE FUNCTION public.pg_research_evidence_immutable();
CREATE TRIGGER pg_learned_vector_immutable BEFORE UPDATE OR DELETE ON public.pg_research_learned_vector FOR EACH ROW EXECUTE FUNCTION public.pg_research_evidence_immutable();
COMMIT;
