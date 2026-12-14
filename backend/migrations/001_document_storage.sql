-- Run once as the backend owner. No grants to Supabase Data API roles.
BEGIN;
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;
CREATE SCHEMA knowvia;
REVOKE ALL ON SCHEMA knowvia FROM PUBLIC, anon, authenticated, service_role;

CREATE TABLE knowvia.documents (
    id smallint PRIMARY KEY CHECK (id = 1),
    filename text NOT NULL CHECK (btrim(filename) <> ''),
    indexed_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE knowvia.document_chunks (
    document_id smallint NOT NULL REFERENCES knowvia.documents(id) ON DELETE CASCADE,
    chunk_index integer NOT NULL CHECK (chunk_index >= 0),
    page_number integer CHECK (page_number >= 1),
    token_count integer NOT NULL CHECK (token_count > 0),
    content text NOT NULL CHECK (btrim(content) <> ''),
    embedding extensions.vector(384) NOT NULL CHECK (extensions.vector_norm(embedding) > 0),
    PRIMARY KEY (document_id, chunk_index)
);

REVOKE ALL ON ALL TABLES IN SCHEMA knowvia FROM PUBLIC, anon, authenticated, service_role;
ALTER TABLE knowvia.documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowvia.document_chunks ENABLE ROW LEVEL SECURITY;
COMMIT;
