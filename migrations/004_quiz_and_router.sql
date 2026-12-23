-- RepoViva Phase 4 & Phase 5 schema: Quizzes (with citation validation) + Router metadata

CREATE TABLE IF NOT EXISTS quizzes (
    id UUID PRIMARY KEY,
    repo_id UUID NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    commit_sha TEXT NOT NULL,
    topic TEXT NOT NULL,
    requested_count INTEGER NOT NULL,
    accepted_count INTEGER NOT NULL DEFAULT 0,
    rejected_count INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    model_name TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_quizzes_repo_id
    ON quizzes (repo_id, created_at DESC);

CREATE TABLE IF NOT EXISTS quiz_questions (
    id BIGSERIAL PRIMARY KEY,
    quiz_id UUID NOT NULL REFERENCES quizzes(id) ON DELETE CASCADE,
    question_text TEXT NOT NULL,
    options JSONB NOT NULL DEFAULT '{}'::jsonb,
    correct_option TEXT,
    explanation TEXT NOT NULL DEFAULT '',
    citation JSONB,
    validation_status TEXT NOT NULL CHECK (validation_status IN ('accepted', 'rejected')),
    rejection_reason TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_quiz_questions_quiz_id
    ON quiz_questions (quiz_id);

-- Phase 5 router columns on query_logs (nullable so earlier rows stay valid).
ALTER TABLE query_logs
    ADD COLUMN IF NOT EXISTS router_method TEXT
    CHECK (router_method IN ('rule', 'ml'));

ALTER TABLE query_logs
    ADD COLUMN IF NOT EXISTS predicted_intent TEXT
    CHECK (predicted_intent IN ('ask', 'scan', 'quiz', 'unsupported'));

ALTER TABLE query_logs
    ADD COLUMN IF NOT EXISTS router_confidence DOUBLE PRECISION;
