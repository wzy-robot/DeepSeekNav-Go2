"""Async OpenAI-Compatible Chat Completions client (DeepSeek / Ollama).

* Uses only the Python standard library (urllib) run inside an executor, so the
  NX does not need httpx/aiohttp installed in whatever interpreter runs it.
* Base URL / model come from Settings; the key comes from ``DEEPSEEK_API_KEY``.
* Key is never logged. On error only the HTTP status and a trimmed body text
  are reported.
"""

from __future__ import annotations

import asyncio
import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass
class ApiResult:
    ok: bool
    content: str = ""
    error: str = ""
    status: int = 0
    latency_ms: float = 0.0
    attempts: int = 1


class DeepSeekAPI:
    def __init__(self, base_url: str, model: str, api_key: str = "",
                 timeout_s: float = 12.0, max_tokens: int = 900,
                 retries: int = 1, disable_thinking: bool = True,
                 reasoning_effort: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        self.timeout_s = float(timeout_s)
        self.max_tokens = int(max_tokens)
        self.retries = int(retries)
        self.disable_thinking = bool(disable_thinking)
        # Ollama qwen3.5: uses "none" to suppress long thinking traces
        self.reasoning_effort = str(reasoning_effort or "")
        # reason why the last request failed (e.g. gateway rejected the thinking field)
        self.last_note = ""

    def endpoint(self) -> str:
        return f"{self.base_url}/chat/completions"

    def _blocking_post(self, payload: dict) -> tuple[int, str]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint(),
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}),
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = resp.read().decode("utf-8", "replace")
                return int(resp.status), body
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:500]
            return int(exc.code), body
        except urllib.error.URLError as exc:
            raise ConnectionError(f"network error: {exc.reason}") from exc
        except socket.timeout:
            raise TimeoutError("socket timeout") from None

    async def complete(self, messages: list[dict], **kwargs) -> ApiResult:
        import time

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": kwargs.get("temperature", 0.2),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "stream": False,
        }
        if self.disable_thinking:
            # deepseek-flash is a reasoning model: without this it spends the whole
            # max_tokens budget on reasoning_content and returns empty content.
            payload["thinking"] = {"type": "disabled"}
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        self.last_note = ""
        t0 = time.monotonic()
        last_err = ""
        status = 0
        attempts = 0
        tried_without_thinking = False
        for attempt in range(max(1, self.retries + 1)):
            attempts += 1
            try:
                code, body = await asyncio.to_thread(self._blocking_post, payload)
                status = code
                if code != 200:
                    last_err = f"HTTP {code}: {body[:200]}"
                    # Some gateways reject unknown fields with 400. If the thinking
                    # switch was rejected, drop it and retry once (compat fallback).
                    if (400 <= code < 500 and not tried_without_thinking
                            and "thinking" in payload and "thinking" in body.lower()):
                        payload.pop("thinking", None)
                        tried_without_thinking = True
                        self.last_note = "gateway rejected thinking field; retried without it"
                        continue
                    if 400 <= code < 500:
                        break  # client error: no point retrying
                    continue
                data = json.loads(body)
                choices = data.get("choices") or []
                if not choices:
                    last_err = "response has no choices"
                    continue
                msg = choices[0].get("message") or {}
                content = msg.get("content")
                if isinstance(content, list):  # some gateways split parts
                    content = "".join(
                        p.get("text", "") for p in content if isinstance(p, dict)
                    )
                if not isinstance(content, str) or not content.strip():
                    reasoning_len = len(msg.get("reasoning_content") or "")
                    finish = choices[0].get("finish_reason")
                    last_err = (
                        f"empty message content (finish_reason={finish}, "
                        f"reasoning_chars={reasoning_len})"
                    )
                    continue
                return ApiResult(
                    ok=True,
                    content=content,
                    status=code,
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    attempts=attempts,
                )
            except (ConnectionError, TimeoutError) as exc:
                last_err = str(exc)
            except json.JSONDecodeError:
                last_err = "invalid JSON body from API"
            except Exception as exc:  # noqa: BLE001 - surface as error string
                last_err = f"{type(exc).__name__}: {exc}"
        return ApiResult(
            ok=False,
            error=last_err or "unknown error",
            status=status,
            latency_ms=(time.monotonic() - t0) * 1000.0,
            attempts=attempts,
        )


class OllamaAPI(DeepSeekAPI):
    """Ollama OpenAI-compatible client for a local slow brain (e.g. qwen3.5:4b).

    No API key is required; ``reasoning_effort="none"`` suppresses the model's
    thinking trace so the strict-JSON planner answer arrives in ``content``.
    """

    def __init__(self, base_url: str, model: str, timeout_s: float = 60.0,
                 max_tokens: int = 1200, retries: int = 1,
                 reasoning_effort: str = "none") -> None:
        super().__init__(base_url, model, "", timeout_s=timeout_s,
                         max_tokens=max_tokens, retries=retries,
                         disable_thinking=False,
                         reasoning_effort=reasoning_effort)
