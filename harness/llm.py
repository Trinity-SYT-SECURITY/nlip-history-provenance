"""Model endpoint configuration. Endpoint and credentials come only from .env."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def endpoint() -> tuple[str, str]:
    base = os.environ.get("LLM_API_BASE", "").rstrip("/")
    key = os.environ.get("LLM_API_KEY", "")
    if not base or not key:
        raise RuntimeError("LLM_API_BASE and LLM_API_KEY must be set in .env")
    return base, key


def endpoint_model_id(public: str) -> str:
    """Model id as the endpoint expects it; any prefix lives only in .env."""
    return os.environ.get("MODEL_ID_PREFIX", "") + public


def public_name(alias: str) -> str:
    """Model name as reported in results, without the endpoint's prefix."""
    return alias.split("/", 1)[-1]
