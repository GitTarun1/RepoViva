"""Typed application settings loaded from environment variables."""

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for RepoViva Phase 1."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    database_url: str = Field(
        default="postgresql://repoviva:repoviva_dev_password@localhost:5432/repoviva",
        alias="DATABASE_URL",
    )

    # Groq LLM
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_model: str = Field(default="openai/gpt-oss-20b", alias="GROQ_MODEL")
    groq_base_url: str = Field(
        default="https://api.groq.com/openai/v1",
        alias="GROQ_BASE_URL",
    )
    groq_reasoning_effort: str | None = Field(default=None, alias="GROQ_REASONING_EFFORT")
    groq_timeout_seconds: float = Field(default=30.0, gt=0, alias="GROQ_TIMEOUT_SECONDS")
    groq_max_retries: int = Field(default=3, ge=0, le=10, alias="GROQ_MAX_RETRIES")
    groq_max_retry_wait_seconds: float = Field(
        default=30.0,
        ge=0,
        le=300,
        alias="GROQ_MAX_RETRY_WAIT_SECONDS",
    )

    # Local embeddings
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL",
    )
    embedding_dim: int = Field(default=384, gt=0, alias="EMBEDDING_DIM")

    # Ingestion safety limits
    max_repo_bytes: int = Field(default=25_000_000, gt=0, alias="MAX_REPO_BYTES")
    max_file_count: int = Field(default=500, gt=0, alias="MAX_FILE_COUNT")
    max_file_bytes: int = Field(default=200_000, gt=0, alias="MAX_FILE_BYTES")
    clone_timeout_seconds: int = Field(default=60, gt=0, alias="CLONE_TIMEOUT_SECONDS")
    index_timeout_seconds: int = Field(default=300, gt=0, alias="INDEX_TIMEOUT_SECONDS")
    max_chunk_lines: int = Field(default=120, gt=10, alias="MAX_CHUNK_LINES")

    # Retrieval
    top_k_chunks: int = Field(default=5, ge=1, le=20, alias="TOP_K_CHUNKS")
    min_similarity_score: float = Field(
        default=0.25,
        ge=-1.0,
        le=1.0,
        alias="MIN_SIMILARITY_SCORE",
    )
    rrf_k: int = Field(default=60, ge=1, le=500, alias="RRF_K")
    hybrid_candidate_multiplier: int = Field(
        default=3,
        ge=1,
        le=10,
        alias="HYBRID_CANDIDATE_MULTIPLIER",
    )
    graph_neighbor_weight: float = Field(
        default=0.35,
        gt=0.0,
        le=1.0,
        alias="GRAPH_NEIGHBOR_WEIGHT",
    )

    # Phase 3 scanning
    scan_timeout_seconds: int = Field(default=120, gt=0, alias="SCAN_TIMEOUT_SECONDS")
    semgrep_bin: str = Field(default="semgrep", alias="SEMGREP_BIN")
    gitleaks_bin: str = Field(default="gitleaks", alias="GITLEAKS_BIN")
    semgrep_config_path: str = Field(
        default="scanner_configs/semgrep_rules.yml",
        alias="SEMGREP_CONFIG_PATH",
    )
    semgrep_ignore_path: str = Field(
        default="scanner_configs/semgrepignore",
        alias="SEMGREP_IGNORE_PATH",
    )
    gitleaks_config_path: str = Field(
        default="scanner_configs/gitleaks.toml",
        alias="GITLEAKS_CONFIG_PATH",
    )

    # Phase 7 rate limiting (in-memory per-IP sliding window, no Redis)
    rate_limit_enabled: bool = Field(default=True, alias="RATE_LIMIT_ENABLED")
    rate_limit_requests: int = Field(default=60, ge=1, alias="RATE_LIMIT_REQUESTS")
    rate_limit_window_seconds: int = Field(default=60, ge=1, alias="RATE_LIMIT_WINDOW_SECONDS")

    # UI -> API
    api_base_url: str = Field(default="http://127.0.0.1:8000", alias="API_BASE_URL")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings loaded from env/.env."""
    return Settings()
