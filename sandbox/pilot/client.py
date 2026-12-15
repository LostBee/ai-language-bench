"""Safe, disk-cached OpenRouter chat-completions client (never prints or logs API keys)."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import httpx

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / ".cache"


def load_openrouter_api_key() -> str | None:
    """Safely load OPENROUTER_API_KEY from environment or local .env without ever echoing it."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    # Check standard .env locations without printing contents
    candidates = [
        Path.cwd() / ".env",
        Path.home() / ".env",
    ]
    for path in candidates:
        if path.is_file():
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    if k.strip() == "OPENROUTER_API_KEY":
                        val = v.strip().strip('"').strip("'")
                        if val:
                            return val
            except OSError:
                continue
    return None


class OpenRouterClient:
    """Content-addressed disk-cached OpenRouter client with exponential backoff."""

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        timeout_s: float = 120.0,
        max_retries: int = 4,
    ) -> None:
        self._api_key = api_key if api_key is not None else load_openrouter_api_key()
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.total_cost_usd = 0.0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.cache_hits = 0
        self.api_calls = 0
        self._lock = threading.Lock()

    def has_key(self) -> bool:
        return bool(self._api_key)

    def _cache_key(self, payload: dict[str, Any]) -> str:
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        response_format: dict[str, Any] | None = None,
        seed: int | None = 42,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        if response_format is not None:
            payload["response_format"] = response_format
        if extra_body:
            payload.update(extra_body)

        ck = self._cache_key(payload)
        cache_path = self.cache_dir / f"{ck}.json"
        if cache_path.is_file():
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            with self._lock:
                self.cache_hits += 1
                self._record_usage(data)
            return data

        if not self._api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set in environment or ~/.env. "
                "Set OPENROUTER_API_KEY before running live OpenRouter calls."
            )

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://tensorfactory.net",
            "X-Title": "ai-language-bench-pilot",
        }

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with httpx.Client(timeout=self.timeout_s) as client:
                    resp = client.post(OPENROUTER_URL, headers=headers, json=payload)
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(20.0, 1.5 * (2 ** attempt)))
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                    continue
                if resp.status_code == 400 and "response_format" in payload:
                    # Some open-weight routes reject response_format=json_object; retry cleanly without it.
                    payload = {k: v for k, v in payload.items() if k != "response_format"}
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"OpenRouter HTTP {resp.status_code}: {resp.text[:400]}")
                data = resp.json()
                finish = ((data.get("choices") or [{}])[0]).get("finish_reason")
                if finish == "error":
                    time.sleep(min(20.0, 1.5 * (2 ** attempt)))
                    last_err = RuntimeError(f"OpenRouter stream error (finish_reason=error): {data.get('error')}")
                    continue
                tmp_path = cache_path.with_suffix(f".{threading.get_ident()}.tmp")
                tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                tmp_path.replace(cache_path)
                with self._lock:
                    self.api_calls += 1
                    self._record_usage(data)
                return data
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_err = exc
                time.sleep(min(20.0, 1.5 * (2 ** attempt)))

        raise RuntimeError(f"OpenRouter request failed after {self.max_retries} attempts: {last_err}")

    def _record_usage(self, data: dict[str, Any]) -> None:
        usage = data.get("usage") or {}
        self.total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.total_completion_tokens += int(usage.get("completion_tokens") or 0)
        cost = usage.get("cost")
        if isinstance(cost, (int, float)):
            self.total_cost_usd += float(cost)

    @staticmethod
    def extract_text(data: dict[str, Any]) -> str:
        choices = data.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        return str(msg.get("content") or "").strip()
