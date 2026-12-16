-- Apply once with older application instances stopped. Never guess a legacy owner.
BEGIN;
SET LOCAL lock_timeout = '5s';
CREATE TABLE knowvia.users (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    email text NOT NULL UNIQUE CHECK (email = lower(btrim(email)) AND length(email) BETWEEN 3 AND 254),
    password_hash text NOT NULL CHECK (password_hash LIKE '$argon2id$%'),
    created_at timestamptz NOT NULL DEFAULT now()
);

-- One active digest per session. Rotation replaces it without extending expiry.
CREATE TABLE knowvia.refresh_tokens (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id uuid NOT NULL REFERENCES knowvia.users(id) ON DELETE CASCADE,
    token_hash bytea UNIQUE NOT NULL CHECK (octet_length(token_hash) = 32),
    created_at timestamptz NOT NULL DEFAULT now(),
    expires_at timestamptz NOT NULL CHECK (expires_at > created_at),
    revoked_at timestamptz
);
CREATE INDEX refresh_user ON knowvia.refresh_tokens(user_id);
CREATE INDEX refresh_expiry ON knowvia.refresh_tokens(expires_at);

CREATE TABLE knowvia.login_limits (
    bucket bytea PRIMARY KEY CHECK (octet_length(bucket) = 32),
    attempts integer NOT NULL CHECK (attempts > 0),
    reset_at timestamptz NOT NULL
);
CREATE INDEX login_expiry ON knowvia.login_limits(reset_at);

ALTER TABLE knowvia.documents
    ADD COLUMN user_id uuid REFERENCES knowvia.users(id) ON DELETE RESTRICT,
    DROP CONSTRAINT documents_content_hash_key,
    ADD UNIQUE (user_id, content_hash),
    ADD CONSTRAINT owner_required CHECK (user_id IS NOT NULL) NOT VALID;
CREATE INDEX documents_owner_id ON knowvia.documents(user_id, id DESC);

ALTER TABLE knowvia.users ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowvia.refresh_tokens ENABLE ROW LEVEL SECURITY;
ALTER TABLE knowvia.login_limits ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON knowvia.users, knowvia.refresh_tokens, knowvia.login_limits
    FROM PUBLIC, anon, authenticated, service_role;
COMMIT;
