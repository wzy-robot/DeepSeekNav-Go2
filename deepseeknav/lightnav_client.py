"""Minimal stdlib WebSocket client for the LightNav serving protocol.

The NX system python has neither torch nor ``websockets``, while the LightNav
ws service (``lightnav/src/lightnav/serving/ws_server.py``) holds the model.
This client speaks the JSON-over-WebSocket protocol with plain sockets:
handshake + masked text frames + server frame parsing (RFC 6455 subset:
text/binary/ping/pong/close, no extensions).  Only what the serving protocol
needs: one text request -> one text response per request.
"""

from __future__ import annotations

import base64
import json
import os
import socket
import struct
import time
import uuid


class WebSocketError(RuntimeError):
    pass


class MinimalWebSocket:
    """Blocking client; call from a worker thread / asyncio.to_thread."""

    def __init__(self, url: str, timeout_s: float = 20.0) -> None:
        # ws://host:port[/path]
        rest = url.split("://", 1)[-1]
        hostport, _, _path = rest.partition("/")
        self.host = hostport.split(":")[0] or "127.0.0.1"
        try:
            # the port lives in the host[:port] segment; a path-only URL has
            # no port and falls back to 80 (old code read the path segment
            # and silently dropped "ws://host:PORT" -> port 80)
            self.port = int(hostport.split(":")[1]) if ":" in hostport else 80
        except (ValueError, IndexError):
            self.port = 80
        self.timeout_s = float(timeout_s)
        self._sock: socket.socket | None = None
        self._buf = b""

    # ------------------------------------------------------------ lifecycle
    def connect(self) -> None:
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        sock.settimeout(self.timeout_s)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET / HTTP/1.1\r\nHost: {self.host}:{self.port}\r\n"
            "Upgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        sock.sendall(req.encode("ascii"))
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = sock.recv(4096)
            if not chunk:
                raise WebSocketError("handshake: connection closed")
            head += chunk
        status = head.split(b"\r\n", 1)[0].decode("ascii", "replace")
        if "101" not in status:
            raise WebSocketError(f"handshake failed: {status}")
        self._sock = sock
        self._buf = head.split(b"\r\n\r\n", 1)[1] if b"\r\n\r\n" in head else b""

    def close(self) -> None:
        if self._sock is None:
            return
        try:
            self._send_frame(0x8, b"")
        except OSError:
            pass
        try:
            self._sock.close()
        finally:
            self._sock = None

    # ------------------------------------------------------------ frames
    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise WebSocketError("connection closed by server")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        mask = os.urandom(4)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        head = bytes([0x80 | opcode])
        n = len(payload)
        if n < 126:
            head += bytes([0x80 | n])
        elif n < 65536:
            head += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            head += bytes([0x80 | 127]) + struct.pack(">Q", n)
        self._sock.sendall(head + mask + masked)

    def _recv_frame(self) -> tuple[int, bytes]:
        b0, b1 = self._recv_exact(2)
        opcode = b0 & 0x0F
        n = b1 & 0x7F
        if n == 126:
            n = struct.unpack(">H", self._recv_exact(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", self._recv_exact(8))[0]
        if b1 & 0x80:  # server frames are unmasked per RFC; tolerate mask anyway
            mask = self._recv_exact(4)
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(self._recv_exact(n)))
        else:
            payload = self._recv_exact(n)
        return opcode, payload

    # ------------------------------------------------------------ messaging
    def send_json(self, obj: dict) -> None:
        self._send_frame(0x1, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def recv_json(self, deadline_s: float | None = None) -> dict:
        t_end = time.monotonic() + (deadline_s if deadline_s else self.timeout_s)
        parts: list[bytes] = []
        while True:
            left = t_end - time.monotonic()
            if left <= 0:
                raise WebSocketError("recv timeout")
            self._sock.settimeout(max(0.05, left))
            opcode, payload = self._recv_frame()
            if opcode == 0x9:      # ping -> pong
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:      # pong
                continue
            if opcode == 0x8:      # close
                raise WebSocketError("server closed")
            parts.append(payload)
            break
        return json.loads(b"".join(parts).decode("utf-8"))

    def request(self, obj: dict, deadline_s: float | None = None) -> dict:
        self.send_json(obj)
        resp = self.recv_json(deadline_s)
        # LightNav-0.5 serving wraps every body in {"action": ..., "data": ...}
        # (ws_server.handle); the adapter/probe contract is the FLAT body
        # (rc/actions/pointing/...).  Unwrap the envelope, keep flat responses
        # untouched for older servers.
        if (isinstance(resp, dict) and "action" in resp
                and isinstance(resp.get("data"), dict) and "rc" not in resp):
            return resp["data"]
        return resp
