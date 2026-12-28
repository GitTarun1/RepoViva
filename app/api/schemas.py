"""Pydantic request and response models for RepoViva API endpoints."""

from datetime import datetime
from typing import Literal
from uuid import UUID
from pydantic import BaseModel, Field

RetrievalModeLiteral = Literal["vector", "keyword", "hybrid"]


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


# --- Security Scanning (facts strictly separated from LLM output) ---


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
