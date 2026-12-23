"""Shared types and dataset loader for Phase 5 intent routing."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Intent = Literal["ask", "scan", "quiz", "unsupported"]
RouterMethod = Literal["rule", "ml"]
INTENTS: tuple[Intent, ...] = ("ask", "scan", "quiz", "unsupported")


class RouteResult(BaseModel):
    """Normalized routing decision returned by either router implementation."""

    method: RouterMethod
    intent: Intent
    confidence: float = Field(..., ge=0.0, le=1.0)
    scores: dict[str, float] = Field(default_factory=dict)


class RouterExample(BaseModel):
    text: str = Field(..., min_length=1)
    intent: Intent


def load_router_dataset(path: Path) -> list[RouterExample]:
    """Load and validate a labeled router dataset JSON file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [RouterExample.model_validate(item) for item in raw]
