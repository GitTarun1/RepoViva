-- RepoViva Phase 2 schema: PostgreSQL Full-Text Search + Evaluation tables

-- Use 'simple' config with punctuation replaced by spaces so code identifiers and file paths tokenize cleanly.
ALTER TABLE code_chunks
    ADD COLUMN IF NOT EXISTS search_tsv tsvector
    GENERATED ALWAYS AS (
        to_tsvector(
            'simple',
            regexp_replace(
                coalesce(file_path, '') || ' ' || coalesce(symbol_name, '') || ' ' || content,
                '[^a-zA-Z0-9]+',
                ' ',
                'g'
            )
        )
    ) STORED;

CREATE INDEX IF NOT EXISTS idx_code_chunks_search_tsv
    ON code_chunks USING gin (search_tsv);

-- Allow Phase 2 retrieval modes in query_logs.
ALTER TABLE query_logs
    DROP CONSTRAINT IF EXISTS query_logs_retrieval_mode_check;

ALTER TABLE query_logs
    ADD CONSTRAINT query_logs_retrieval_mode_check
    CHECK (retrieval_mode IN ('vector', 'keyword', 'hybrid'));

CREATE TABLE IF NOT EXISTS eval_runs (
    id UUID PRIMARY KEY,
    repo_id UUID NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    dataset_version TEXT NOT NULL,
    retrieval_mode TEXT NOT NULL CHECK (retrieval_mode IN ('vector', 'keyword', 'hybrid')),
    total_questions INTEGER NOT NULL,
    answerable_count INTEGER NOT NULL,
    unanswerable_count INTEGER NOT NULL,
    recall_at_5 DOUBLE PRECISION,
    mrr DOUBLE PRECISION,
    citation_accuracy DOUBLE PRECISION,
    faithfulness_score DOUBLE PRECISION,
    abstention_accuracy DOUBLE PRECISION,
    avg_latency_ms DOUBLE PRECISION NOT NULL,
    notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_eval_runs_repo_id
    ON eval_runs (repo_id, created_at DESC);

CREATE TABLE IF NOT EXISTS eval_results (
    id BIGSERIAL PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
    question_id TEXT NOT NULL,
    question TEXT NOT NULL,
    expected_sources JSONB NOT NULL DEFAULT '[]'::jsonb,
    retrieved_sources JSONB NOT NULL DEFAULT '[]'::jsonb,
    is_unanswerable BOOLEAN NOT NULL DEFAULT FALSE,
    recalled_at_5 DOUBLE PRECISION,
    reciprocal_rank DOUBLE PRECISION,
    abstained BOOLEAN,
    citation_valid DOUBLE PRECISION,
    faithfulness_ok BOOLEAN,
    latency_ms INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_eval_results_run_id
    ON eval_results (run_id);
