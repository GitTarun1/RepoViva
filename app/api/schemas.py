"""Pydantic request and response models for Phase 1 API endpoints."""

from datetime import datetime
from uuid import UUID
from pydantic import BaseModel, Field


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
    retrieval_mode: str = "vector"
    retrieval_latency_ms: int
    llm_latency_ms: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    model: str | None = None
