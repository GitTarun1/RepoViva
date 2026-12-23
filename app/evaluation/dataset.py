"""Pydantic models and loader for versioned Q&A evaluation datasets."""

import json
from pathlib import Path
from pydantic import BaseModel, Field


class ExpectedSource(BaseModel):
    """Expected file (and optional line range) supporting a ground-truth answer."""

    file_path: str
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)


class EvalQuestion(BaseModel):
    """Single question in an evaluation dataset."""

    id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    expected_sources: list[ExpectedSource] = Field(default_factory=list)
    is_unanswerable: bool = False
    category: str = "general"


class EvalDataset(BaseModel):
    """Versioned benchmark dataset."""

    dataset_version: str = Field(..., min_length=1)
    description: str = ""
    questions: list[EvalQuestion] = Field(..., min_length=1)


def load_eval_dataset(path: Path) -> EvalDataset:
    """Load and validate an evaluation dataset JSON file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return EvalDataset.model_validate(raw)
