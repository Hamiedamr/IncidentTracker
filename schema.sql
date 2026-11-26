CREATE TABLE IF NOT EXISTS redaction_audit_log (
    id BIGSERIAL PRIMARY KEY,
    thread_id VARCHAR(64) NOT NULL,
    stage VARCHAR(32) NOT NULL,
    tool_name VARCHAR(128) NULL,
    redaction_counts JSONB NOT NULL DEFAULT '{}'::jsonb,
    truncated BOOLEAN NOT NULL DEFAULT FALSE,
    original_length INTEGER NOT NULL CHECK (original_length >= 0),
    final_length INTEGER NOT NULL CHECK (final_length >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Re-applied on every startup so existing volumes pick up new audit stages.
ALTER TABLE redaction_audit_log DROP CONSTRAINT IF EXISTS redaction_audit_log_stage_check;

ALTER TABLE redaction_audit_log ADD CONSTRAINT redaction_audit_log_stage_check
    CHECK (stage IN ('ingress', 'tool_output', 'summary', 'memory_write'));

CREATE INDEX IF NOT EXISTS idx_redaction_audit_thread_created
    ON redaction_audit_log (thread_id, created_at);

CREATE INDEX IF NOT EXISTS idx_redaction_audit_stage_created
    ON redaction_audit_log (stage, created_at);
