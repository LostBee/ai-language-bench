"""Thread-safe, content-addressed disk-cached OpenAI-compatible LLM client (OpenRouter or local)."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from .config import DEFAULT_CALL_TIMEOUT_S, OPENROUTER_BASE_URL


def load_api_key(env_var: str = "OPENROUTER_API_KEY") -> str | None:
    """Safely load API key from environment or local .env without ever printing or logging it."""
    key = os.environ.get(env_var, "").strip()
    if key:
        return key
    for path in (Path.cwd() / ".env", Path.home() / ".env"):
        if path.is_file():
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    if k.strip() == env_var:
                        val = v.strip().strip('"').strip("'")
                        if val:
                            return val
            except OSError:
                continue
    return None


class CachedLLMClient:
    """OpenAI-compatible client with SHA-256 disk caching, retries, and cost/token tracking."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        api_key: str | None = None,
        default_base_url: str = OPENROUTER_BASE_URL,
        timeout_s: float = DEFAULT_CALL_TIMEOUT_S,
        max_retries: int = 5,
        max_timeout_retries: int = 1,
    ) -> None:
        self._api_key = api_key if api_key is not None else load_api_key("OPENROUTER_API_KEY")
        self.default_base_url = default_base_url
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.max_timeout_retries = max_timeout_retries
        self.total_cost_usd = 0.0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_reasoning_tokens = 0
        self.cache_hits = 0
        self.api_calls = 0
        self._lock = threading.Lock()

    def has_key(self) -> bool:
        return bool(self._api_key)

    @staticmethod
    def _cache_key(base_url: str, payload: dict[str, Any]) -> str:
        blob = json.dumps({"url": base_url, "payload": payload}, sort_keys=True, ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        seed: int | None = 42,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = base_url or self.default_base_url
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        if extra_body:
            payload.update(extra_body)

        ck = self._cache_key(url, payload)
        cache_path = self.cache_dir / f"{ck}.json"
        if cache_path.is_file():
            for _ in range(3):
                try:
                    data = json.loads(cache_path.read_text(encoding="utf-8"))
                    with self._lock:
                        self.cache_hits += 1
                        self._record_usage(data)
                    return data
                except (PermissionError, OSError, json.JSONDecodeError):
                    time.sleep(0.05)

        is_local = url.startswith("http://localhost") or url.startswith("http://127.0.0.1")
        if not is_local and not self._api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set in environment or ~/.env. "
                "Set OPENROUTER_API_KEY or pass --base-url http://localhost:... for local models."
            )

        headers = {"Content-Type": "application/json"}
        if self._api_key and not is_local:
            headers["Authorization"] = f"Bearer {self._api_key}"
        if "openrouter.ai" in url:
            headers["HTTP-Referer"] = "https://tensorfactory.net"
            headers["X-Title"] = "ai-language-bench"

        last_err: Exception | None = None
        timeout_attempts = 0
        for attempt in range(self.max_retries):
            try:
                with httpx.Client(timeout=self.timeout_s) as client:
                    resp = client.post(url, headers=headers, json=payload)
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(25.0, 1.5 * (2 ** attempt)))
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                    continue
                if resp.status_code == 402 and "in_flight_budget_exhausted" in resp.text and attempt < 2:
                    time.sleep(15.0)
                    last_err = RuntimeError(f"HTTP 402 in-flight budget settling: {resp.text[:300]}")
                    continue
                if resp.status_code == 400 and "reasoning" in payload:
                    # Fallback cleanly if a non-reasoning model rejects the reasoning parameter.
                    payload = {k: v for k, v in payload.items() if k != "reasoning"}
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"LLM API HTTP {resp.status_code}: {resp.text[:400]}")
                data = resp.json()
                finish = ((data.get("choices") or [{}])[0]).get("finish_reason")
                if finish == "error":
                    # Never cache transient stream/provider errors; retry cleanly.
                    time.sleep(min(25.0, 1.5 * (2 ** attempt)))
                    last_err = RuntimeError(f"Upstream stream error (finish_reason=error): {data.get('error')}")
                    continue
                tmp = cache_path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                try:
                    os.replace(tmp, cache_path)
                except PermissionError:
                    # Another parallel worker replaced the same content-addressed SHA-256 entry simultaneously.
                    try:
                        tmp.unlink(missing_ok=True)
                    except OSError:
                        pass
                with self._lock:
                    self.api_calls += 1
                    self._record_usage(data)
                return data
            except httpx.TimeoutException as exc:
                last_err = exc
                timeout_attempts += 1
                if timeout_attempts > self.max_timeout_retries:
                    raise RuntimeError(
                        f"LLM API request timed out after {timeout_attempts} attempt(s) "
                        f"({self.timeout_s:.0f}s limit per call): {exc}"
                    ) from exc
                time.sleep(3.0)
            except httpx.TransportError as exc:
                last_err = exc
                time.sleep(min(25.0, 1.5 * (2 ** attempt)))

        raise RuntimeError(f"LLM API request failed after {self.max_retries} attempts: {last_err}")

    def _record_usage(self, data: dict[str, Any]) -> None:
        usage = data.get("usage") or {}
        self.total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.total_completion_tokens += int(usage.get("completion_tokens") or 0)
        ctd = usage.get("completion_tokens_details") or {}
        self.total_reasoning_tokens += int(ctd.get("reasoning_tokens") or 0)
        cost = usage.get("cost")
        if isinstance(cost, (int, float)):
            self.total_cost_usd += float(cost)

    def usage_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "api_calls": self.api_calls,
                "cache_hits": self.cache_hits,
                "prompt_tokens": self.total_prompt_tokens,
                "completion_tokens": self.total_completion_tokens,
                "reasoning_tokens": self.total_reasoning_tokens,
                "cost_usd": round(self.total_cost_usd, 6),
            }

    @staticmethod
    def extract_text(data: dict[str, Any]) -> str:
        choices = data.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        return str(msg.get("content") or "").strip()

    @staticmethod
    def extract_finish_reason(data: dict[str, Any]) -> str | None:
        choices = data.get("choices") or []
        if not choices:
            return None
        return choices[0].get("finish_reason")
