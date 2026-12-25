-- Additive migration. Historical scope and evidence survive source deletion.
BEGIN;
CREATE TABLE knowvia.conversations (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id uuid NOT NULL REFERENCES knowvia.users(id) ON DELETE CASCADE,
    title text CHECK (length(btrim(title)) BETWEEN 1 AND 120),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    message_count bigint NOT NULL DEFAULT 0 CHECK (message_count >= 0 AND message_count % 2 = 0),
    lease_id uuid,
    lease_until timestamptz,
    CHECK ((lease_id IS NULL) = (lease_until IS NULL)),
    UNIQUE (user_id, id)
);
CREATE INDEX conversation_history ON knowvia.conversations(user_id, updated_at DESC, id DESC);

CREATE TABLE knowvia.messages (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id uuid NOT NULL,
    conversation_id uuid NOT NULL,
    request_id uuid NOT NULL,
    position bigint NOT NULL CHECK (position > 0),
    role text NOT NULL CHECK (role IN ('user','assistant')),
    content text NOT NULL CHECK (length(content) > 0),
    document_id bigint CHECK (document_id > 0),
    filename text,
    citation_status text CHECK (citation_status IN ('cited','insufficient','missing','malformed','unsupported')),
    citations jsonb NOT NULL DEFAULT '[]' CHECK (jsonb_typeof(citations) = 'array'),
    sources jsonb NOT NULL DEFAULT '[]' CHECK (jsonb_typeof(sources) = 'array'),
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (user_id,conversation_id) REFERENCES knowvia.conversations(user_id,id) ON DELETE CASCADE,
    CHECK ((document_id IS NULL) = (filename IS NULL)),
    CHECK ((role='user') = (position % 2 = 1)),
    CHECK ((role='user') = (citation_status IS NULL)),
    UNIQUE (conversation_id,position),
    UNIQUE (conversation_id,request_id,role)
);
ALTER TABLE knowvia.conversations ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowvia.messages ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON knowvia.conversations,knowvia.messages FROM PUBLIC,anon,authenticated,service_role;
COMMIT;
