-- Run once after 001. Step 5 allowed only id=1 and did not retain file bytes.
BEGIN;
ALTER TABLE knowvia.document_chunks DROP CONSTRAINT document_chunks_document_id_fkey;
ALTER TABLE knowvia.documents
    DROP CONSTRAINT documents_id_check,
    ALTER COLUMN id TYPE bigint,
    ADD COLUMN content_hash text UNIQUE CHECK (content_hash ~ '^[0-9a-f]{64}$'),
    ADD COLUMN file_size bigint CHECK (file_size > 0),
    ADD COLUMN file_type text CHECK (file_type IN ('pdf', 'txt'));
ALTER TABLE knowvia.documents ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (START WITH 2);
UPDATE knowvia.documents SET file_type = lower(right(filename, 3))
    WHERE lower(right(filename, 4)) IN ('.pdf', '.txt');
ALTER TABLE knowvia.documents ADD CONSTRAINT document_metadata_required CHECK (
    (id = 1 AND content_hash IS NULL AND file_size IS NULL)
    OR (content_hash IS NOT NULL AND file_size IS NOT NULL AND file_type IS NOT NULL)
);
ALTER TABLE knowvia.document_chunks ALTER COLUMN document_id TYPE bigint;
ALTER TABLE knowvia.document_chunks ADD FOREIGN KEY (document_id)
    REFERENCES knowvia.documents(id) ON DELETE CASCADE;
REVOKE ALL ON SEQUENCE knowvia.documents_id_seq FROM PUBLIC, anon, authenticated, service_role;
COMMIT;
