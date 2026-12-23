-- RepoViva Phase 3 schema: Security scanning (scanner facts strictly separated from LLM output)

CREATE TABLE IF NOT EXISTS security_scans (
    id UUID PRIMARY KEY,
    repo_id UUID NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    commit_sha TEXT NOT NULL,
    scanner TEXT NOT NULL CHECK (scanner IN ('semgrep', 'gitleaks')),
    scanner_version TEXT,
    config_version TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('completed', 'failed', 'unavailable')),
    finding_count INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_security_scans_repo_id
    ON security_scans (repo_id, created_at DESC);

CREATE TABLE IF NOT EXISTS security_findings (
    id BIGSERIAL PRIMARY KEY,
    scan_id UUID NOT NULL REFERENCES security_scans(id) ON DELETE CASCADE,
    repo_id UUID NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    commit_sha TEXT NOT NULL,
    scanner TEXT NOT NULL CHECK (scanner IN ('semgrep', 'gitleaks')),
    rule_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    file_path TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    -- Deterministic scanner facts (masked before storage, never rewritten by LLM)
    raw_message TEXT NOT NULL,
    snippet_masked TEXT NOT NULL,
    -- On-demand LLM analysis (stored strictly separately, nullable)
    llm_explanation TEXT,
    llm_recommendation TEXT,
    llm_model TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_security_findings_scan_id
    ON security_findings (scan_id);

CREATE INDEX IF NOT EXISTS idx_security_findings_repo_id
    ON security_findings (repo_id, created_at DESC);
