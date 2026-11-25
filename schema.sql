CREATE TABLE IF NOT EXISTS redaction_audit_log (
    id BIGSERIAL PRIMARY KEY,
    thread_id VARCHAR(64) NOT NULL,
    stage VARCHAR(32) NOT NULL CHECK (stage IN ('ingress', 'tool_output')),
    tool_name VARCHAR(128) NULL,
    redaction_counts JSONB NOT NULL DEFAULT '{}'::jsonb,
    truncated BOOLEAN NOT NULL DEFAULT FALSE,
    original_length INTEGER NOT NULL CHECK (original_length >= 0),
    final_length INTEGER NOT NULL CHECK (final_length >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_redaction_audit_thread_created
    ON redaction_audit_log (thread_id, created_at);

CREATE INDEX IF NOT EXISTS idx_redaction_audit_stage_created
    ON redaction_audit_log (stage, created_at);
