-- RepoViva Phase 6 schema: Code Graph (call & inheritance edges stored in PostgreSQL)

CREATE TABLE IF NOT EXISTS code_edges (
    id BIGSERIAL PRIMARY KEY,
    repo_id UUID NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    commit_sha TEXT NOT NULL,
    source_chunk_id BIGINT NOT NULL REFERENCES code_chunks(id) ON DELETE CASCADE,
    target_symbol TEXT NOT NULL,
    target_chunk_id BIGINT REFERENCES code_chunks(id) ON DELETE SET NULL,
    edge_kind TEXT NOT NULL CHECK (edge_kind IN ('calls', 'inherits')),
    line_number INTEGER NOT NULL CHECK (line_number >= 1),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_code_edges_repo_source
    ON code_edges (repo_id, source_chunk_id);

CREATE INDEX IF NOT EXISTS idx_code_edges_repo_target
    ON code_edges (repo_id, target_chunk_id);

-- Allow hybrid_graph retrieval mode in query_logs and eval_runs.
ALTER TABLE query_logs
    DROP CONSTRAINT IF EXISTS query_logs_retrieval_mode_check;

ALTER TABLE query_logs
    ADD CONSTRAINT query_logs_retrieval_mode_check
    CHECK (retrieval_mode IN ('vector', 'keyword', 'hybrid', 'hybrid_graph'));

ALTER TABLE eval_runs
    DROP CONSTRAINT IF EXISTS eval_runs_retrieval_mode_check;

ALTER TABLE eval_runs
    ADD CONSTRAINT eval_runs_retrieval_mode_check
    CHECK (retrieval_mode IN ('vector', 'keyword', 'hybrid', 'hybrid_graph'));
