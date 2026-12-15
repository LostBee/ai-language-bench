"""Pinned benchmark configuration, decoder panel specs, and OpenAI-compatible backend settings."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import BENCHMARK_VERSION

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

SPEC_MAX_CHARS = 3000
REPAIR_LAMBDA = 1.5
DEFAULT_RUNS = 5
DEFAULT_DEV_COUNT = 20
DEFAULT_TEST_COUNT = 60  # v0 pilot release (100% human-auditable); scalable to 100 for v1.0
DEFAULT_HIDDEN_RATIO = 1.0 / 3.0  # 20 hidden-domain out of 60 items (40 core + 20 hidden)
DEFAULT_MODEL_REASONING_EFFORT: str | None = "medium"  # Disclosed uniform reasoning tier across all models
DEFAULT_MODEL_REASONING_MAX_TOKENS: int | None = None  # Use level-based effort (honored across all providers)
DEFAULT_MODEL_MAX_TOKENS = 65536  # Generous cap so medium-effort thinking models never truncate Call 1/2
DEFAULT_CALL_TIMEOUT_S = 600.0  # Generous per-call wall-clock timeout (10 min)
DEFAULT_DECODER_MAX_TOKENS = 512


@dataclass(frozen=True)
class DecoderSpec:
    """Pinned open-weight decoder specification supporting OpenRouter or local OpenAI-compatible endpoints."""

    family: str
    model_id: str
    hf_repo: str
    base_url: str = OPENROUTER_BASE_URL
    extra_body: dict[str, Any] = field(default_factory=dict)
    max_tokens: int = DEFAULT_DECODER_MAX_TOKENS

    def to_manifest(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "model_id": self.model_id,
            "hf_repo": self.hf_repo,
            "base_url": self.base_url,
            "extra_body": dict(self.extra_body),
            "max_tokens": self.max_tokens,
        }


# Locked 3-decoder open-weight panel from Phase 1 pilot (DECISIONS.md D15):
# 3 distinct developers, 100.0% Plain-English majority ceiling, >=0.989 paraphrase fidelity.
DEFAULT_DECODERS: tuple[DecoderSpec, ...] = (
    DecoderSpec(
        family="qwen",
        model_id="qwen/qwen3.5-9b",
        hf_repo="Qwen/Qwen3.5-9B",
        extra_body={"reasoning": {"effort": "none"}},
    ),
    DecoderSpec(
        family="google",
        model_id="google/gemma-4-26b-a4b-it",
        hf_repo="google/gemma-4-26b-a4b-it",
        extra_body={"reasoning": {"effort": "none"}},
    ),
    DecoderSpec(
        family="mistral",
        model_id="mistralai/ministral-8b-2512",
        hf_repo="mistralai/Ministral-3-8B-Instruct-2512",
    ),
)


@dataclass
class WorkspacePaths:
    """Standard workspace paths keeping private items/runs strictly separated from public exports."""

    root: Path = field(default_factory=lambda: Path.cwd())
    version: str = BENCHMARK_VERSION

    @property
    def public_data_dir(self) -> Path:
        return self.root / "data" / "public"

    @property
    def private_data_dir(self) -> Path:
        return self.root / "data" / "private"

    @property
    def dev_path(self) -> Path:
        return self.public_data_dir / f"dev_v{self.version}.json"

    @property
    def commitment_path(self) -> Path:
        return self.public_data_dir / f"commitment_v{self.version}.json"

    @property
    def test_path(self) -> Path:
        return self.private_data_dir / f"test_v{self.version}.json"

    @property
    def cache_dir(self) -> Path:
        return self.private_data_dir / ".cache"

    @property
    def runs_dir(self) -> Path:
        return self.private_data_dir / "runs" / f"v{self.version}"

    @property
    def results_dir(self) -> Path:
        return self.root / "results" / f"v{self.version}"

    def ensure_dirs(self) -> None:
        self.public_data_dir.mkdir(parents=True, exist_ok=True)
        self.private_data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
