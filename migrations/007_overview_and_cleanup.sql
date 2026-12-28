-- RepoViva migration 007: overview docs + file tree, remove unused graph & router schema

-- 1. Store a trimmed repository file tree summary for general Ask questions.
ALTER TABLE repositories
    ADD COLUMN IF NOT EXISTS file_tree TEXT NOT NULL DEFAULT '';

-- 2. Allow markdown docs and config/dependency files in code_chunks.
ALTER TABLE code_chunks
    DROP CONSTRAINT IF EXISTS code_chunks_language_check;

ALTER TABLE code_chunks
    ADD CONSTRAINT code_chunks_language_check
    CHECK (language IN ('python', 'java', 'markdown', 'config'));

ALTER TABLE code_chunks
    DROP CONSTRAINT IF EXISTS code_chunks_symbol_kind_check;

ALTER TABLE code_chunks
    ADD CONSTRAINT code_chunks_symbol_kind_check
    CHECK (symbol_kind IN ('class', 'function', 'method', 'module_fallback', 'document'));

-- 3. Remove unused code graph table and hybrid_graph retrieval mode.
DROP TABLE IF EXISTS code_edges;

UPDATE query_logs
SET retrieval_mode = 'hybrid'
WHERE retrieval_mode = 'hybrid_graph';

UPDATE eval_runs
SET retrieval_mode = 'hybrid'
WHERE retrieval_mode = 'hybrid_graph';

ALTER TABLE query_logs
    DROP CONSTRAINT IF EXISTS query_logs_retrieval_mode_check;

ALTER TABLE query_logs
    ADD CONSTRAINT query_logs_retrieval_mode_check
    CHECK (retrieval_mode IN ('vector', 'keyword', 'hybrid'));

ALTER TABLE eval_runs
    DROP CONSTRAINT IF EXISTS eval_runs_retrieval_mode_check;

ALTER TABLE eval_runs
    ADD CONSTRAINT eval_runs_retrieval_mode_check
    CHECK (retrieval_mode IN ('vector', 'keyword', 'hybrid'));

-- 4. Remove leftover router columns from query_logs.
ALTER TABLE query_logs
    DROP COLUMN IF EXISTS router_method;

ALTER TABLE query_logs
    DROP COLUMN IF EXISTS predicted_intent;

ALTER TABLE query_logs
    DROP COLUMN IF EXISTS router_confidence;
