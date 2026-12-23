"""Pydantic request and response models for Phase 1, 2, and 3 API endpoints."""

from datetime import datetime
from typing import Literal
from uuid import UUID
from pydantic import BaseModel, Field

RetrievalModeLiteral = Literal["vector", "keyword", "hybrid", "hybrid_graph"]


class HealthResponse(BaseModel):
    status: str
    database: str
    groq_model: str
    embedding_model: str


class CreateRepoRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=300, examples=["https://github.com/owner/repo"])


class RepoSummaryResponse(BaseModel):
    id: UUID
    url: str
    owner: str
    name: str
    commit_sha: str
    status: str
    file_count: int
    chunk_count: int
    total_bytes: int
    indexing_duration_ms: int | None
    error_count: int = 0
    already_indexed: bool = False
    error_message: str | None = None
    created_at: datetime | None = None


class IndexingErrorResponse(BaseModel):
    id: int
    file_path: str | None
    stage: str
    error_type: str
    message: str
    created_at: datetime


class RepoDetailResponse(RepoSummaryResponse):
    errors: list[IndexingErrorResponse] = Field(default_factory=list)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    retrieval_mode: RetrievalModeLiteral = "vector"


class CitationResponse(BaseModel):
    chunk_id: int
    file_path: str
    start_line: int
    end_line: int
    commit_sha: str
    symbol_name: str | None = None
    content: str
    similarity: float


class AskResponse(BaseModel):
    repo_id: UUID
    commit_sha: str
    question: str
    answer: str
    abstained: bool
    citations: list[CitationResponse] = Field(default_factory=list)
    retrieval_mode: RetrievalModeLiteral = "vector"
    retrieval_latency_ms: int
    llm_latency_ms: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    model: str | None = None


# --- Phase 2: Evaluation ---


class EvalRunRequest(BaseModel):
    retrieval_mode: RetrievalModeLiteral = "hybrid"
    dataset_path: str = Field(
        default="eval_data/sample_40_questions.json",
        min_length=1,
        max_length=300,
    )
    run_generation: bool = False
    resume_run_id: UUID | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    notes: str | None = Field(default=None, max_length=500)


class EvalRunResponse(BaseModel):
    run_id: UUID
    repo_id: UUID
    dataset_version: str
    retrieval_mode: RetrievalModeLiteral
    status: str = "completed"
    total_questions: int
    answerable_count: int
    unanswerable_count: int
    completed_count: int = 0
    failed_count: int = 0
    recall_at_5: float | None = None
    mrr: float | None = None
    citation_accuracy: float | None = None
    faithfulness_score: float | None = None
    abstention_accuracy: float | None = None
    avg_latency_ms: float
    unfinished_question_ids: list[str] = Field(default_factory=list)
    notes: str | None = None
    error_message: str | None = None
    created_at: datetime | None = None


# --- Phase 3: Security Scanning (facts strictly separated from LLM output) ---


class FindingFacts(BaseModel):
    """Deterministic facts emitted directly by Semgrep or Gitleaks."""

    scanner: Literal["semgrep", "gitleaks"]
    rule_id: str
    severity: str
    file_path: str
    start_line: int
    end_line: int
    commit_sha: str
    raw_message: str
    snippet_masked: str


class FindingLLMAnalysis(BaseModel):
    """Optional on-demand LLM explanation & remediation (NOT scanner output)."""

    explanation: str
    recommendation: str
    model: str


class SecurityFindingResponse(BaseModel):
    id: int
    scan_id: UUID
    facts: FindingFacts
    llm_analysis: FindingLLMAnalysis | None = None
    created_at: datetime | None = None


class SecurityScanResponse(BaseModel):
    scan_id: UUID
    repo_id: UUID
    commit_sha: str
    scanner: Literal["semgrep", "gitleaks"]
    scanner_version: str | None = None
    config_version: str
    status: Literal["completed", "failed", "unavailable"]
    finding_count: int
    duration_ms: int
    error_message: str | None = None
    created_at: datetime | None = None


class RepoScansResponse(BaseModel):
    scans: list[SecurityScanResponse] = Field(default_factory=list)
    findings: list[SecurityFindingResponse] = Field(default_factory=list)


# --- Phase 4: Quizzes ---


class CreateQuizRequest(BaseModel):
    topic: str = Field(..., min_length=1, max_length=300)
    count: int = Field(default=3, ge=1, le=10)
    retrieval_mode: RetrievalModeLiteral = "hybrid"


class QuizCitationResponse(BaseModel):
    chunk_id: int
    file_path: str
    start_line: int
    end_line: int
    commit_sha: str
    quote: str


class QuizQuestionResponse(BaseModel):
    id: int | None = None
    question_text: str
    options: dict[str, str] = Field(default_factory=dict)
    correct_option: str | None = None
    explanation: str = ""
    citation: QuizCitationResponse | None = None
    validation_status: Literal["accepted", "rejected"]
    rejection_reason: str | None = None


class QuizResponse(BaseModel):
    quiz_id: UUID
    repo_id: UUID
    commit_sha: str
    topic: str
    requested_count: int
    accepted_count: int
    rejected_count: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    model_name: str | None = None
    questions: list[QuizQuestionResponse] = Field(default_factory=list)
    created_at: datetime | None = None


# --- Phase 5: Router ---


class RouteRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)


class RouteResponse(BaseModel):
    method: Literal["rule", "ml"]
    intent: Literal["ask", "scan", "quiz", "unsupported"]
    confidence: float
    scores: dict[str, float] = Field(default_factory=dict)


# --- Phase 6: Code Graph ---


class CodeEdgeResponse(BaseModel):
    id: int
    source_chunk_id: int
    source_file_path: str
    source_symbol_name: str | None = None
    target_symbol: str
    target_chunk_id: int | None = None
    target_file_path: str | None = None
    target_symbol_name: str | None = None
    edge_kind: Literal["calls", "inherits"]
    line_number: int


class RepoGraphResponse(BaseModel):
    repo_id: UUID
    total_edges: int
    resolved_edges: int
    unresolved_edges: int
    edges: list[CodeEdgeResponse] = Field(default_factory=list)
