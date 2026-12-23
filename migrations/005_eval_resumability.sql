-- RepoViva Fix 7: Per-question evaluation persistence, resumability, and rate-limit safety

ALTER TABLE eval_runs
    ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'completed'
    CHECK (status IN ('running', 'partial', 'completed', 'failed'));

ALTER TABLE eval_runs
    ADD COLUMN IF NOT EXISTS completed_count INTEGER NOT NULL DEFAULT 0;

ALTER TABLE eval_runs
    ADD COLUMN IF NOT EXISTS failed_count INTEGER NOT NULL DEFAULT 0;

ALTER TABLE eval_runs
    ADD COLUMN IF NOT EXISTS error_message TEXT;

ALTER TABLE eval_results
    ADD COLUMN IF NOT EXISTS generation_status TEXT NOT NULL DEFAULT 'skipped'
    CHECK (generation_status IN ('pending', 'ok', 'failed', 'skipped'));

ALTER TABLE eval_results
    ADD COLUMN IF NOT EXISTS error_message TEXT;

CREATE UNIQUE INDEX IF NOT EXISTS idx_eval_results_run_question_unique
    ON eval_results (run_id, question_id);
