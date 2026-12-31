"""Relay client: implements the same async ``complete()`` contract as DeepSeekAPI
but forwards requests through a shared folder (outbox/inbox).

Used when the NX cannot reach the company API directly and a workstation-side
worker (``scripts/relay_bridge.py``) performs the call on its behalf.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid

from .api import ApiResult


class RelayClient:
    def __init__(self, relay_dir: str, timeout_s: float = 30.0, max_tokens: int = 900) -> None:
        self.dir = relay_dir
        self.outbox = os.path.join(self.dir, "outbox")
        self.inbox = os.path.join(self.dir, "inbox")
        os.makedirs(self.outbox, exist_ok=True)
        os.makedirs(self.inbox, exist_ok=True)
        self.timeout_s = float(timeout_s)
        self.max_tokens = int(max_tokens)

    async def complete(self, messages: list[dict], **kwargs) -> ApiResult:
        req_id = uuid.uuid4().hex[:12]
        payload = {
            "id": req_id,
            "messages": messages,
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "temperature": kwargs.get("temperature", 0.2),
            "created": time.time(),
        }
        tmp = os.path.join(self.outbox, f"req_{req_id}.tmp")
        final = os.path.join(self.outbox, f"req_{req_id}.json")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        os.replace(tmp, final)

        t0 = time.monotonic()
        resp_path = os.path.join(self.inbox, f"res_{req_id}.json")
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            await asyncio.sleep(0.15)
            if os.path.isfile(resp_path):
                try:
                    with open(resp_path, "r", encoding="utf-8") as fh:
                        data = json.load(fh)
                except (OSError, json.JSONDecodeError):
                    continue
                ok = bool(data.get("ok"))
                return ApiResult(
                    ok=ok,
                    content=str(data.get("content", "")),
                    error=str(data.get("error", "")),
                    status=int(data.get("status", 0)),
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    attempts=int(data.get("attempts", 1)),
                )
        return ApiResult(
            ok=False,
            error=f"relay timeout after {self.timeout_s:.1f}s (id={req_id})",
            latency_ms=(time.monotonic() - t0) * 1000.0,
        )
