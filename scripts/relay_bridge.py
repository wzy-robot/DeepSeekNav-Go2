"""Desktop-side relay worker (中继模式).

NX (RelayClient) writes request JSON files into <dir>/outbox. This worker calls
the multimodal API with the desktop's own credentials and writes the answer back
to <dir>/inbox as res_<id>.json.

Transport modes:
* local folder (``--dir <shared dir>``): outbox/inbox are ordinary files.
* remote folder on the NX (``--ssh nvidia-3 --dir /home/nvidia/.../relay``):
  uses a single persistent SSH/SFTP session (paramiko), so each poll is just a
  directory listing instead of a new ssh handshake (each poll ~ms instead of ~1s,
  which matters because the NX waits for the reply with a short timeout).

Run on the Windows workstation:
    pip install paramiko        # required for --ssh mode
    python scripts/relay_bridge.py --ssh nvidia-3 \
        --dir /home/nvidia/wanyi_go2_control/src/DeepSeekNav/relay \
        [--once] [--poll 0.04] [--max-age-min 10]

Credentials come from the desktop environment only (DEEPSEEK_BASE_URL /
DEEPSEEK_API_KEY / DEEPSEEK_MODEL); they are never printed or written to disk.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepseeknav.api import DeepSeekAPI
from deepseeknav.settings import load_settings, require_api_key

ENV_BASE = "DEEPSEEK_BASE_URL"
ENV_MODEL = "DEEPSEEK_MODEL"
REQ_RE = re.compile(r"^req_[0-9a-f]{12}\.json$")


# ---------------------------------------------------------------------------
# local transport
# ---------------------------------------------------------------------------
def _write_response_local(inbox: str, req_id: str, payload: dict) -> None:
    tmp = os.path.join(inbox, f"res_{req_id}.tmp")
    final = os.path.join(inbox, f"res_{req_id}.json")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    os.replace(tmp, final)


def _list_local(outbox: str, inbox: str) -> list[str]:
    out = []
    for path in sorted(glob.glob(os.path.join(outbox, "req_*.json"))):
        req_id = os.path.basename(path)[4:-5]
        if not os.path.exists(os.path.join(inbox, f"res_{req_id}.json")):
            out.append(req_id)
    return out


def _read_local(outbox: str, req_id: str) -> dict | None:
    try:
        with open(os.path.join(outbox, f"req_{req_id}.json"), "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------------------
# ssh transport (relay dir lives on the NX)
# ---------------------------------------------------------------------------
def _ssh_alias_info(alias: str) -> dict:
    """Resolve HostName / User / IdentityFile from ~/.ssh/config (simple subset)."""
    info: dict = {"hostname": alias, "user": "", "identityfile": []}
    cfg = os.path.join(os.path.expanduser("~"), ".ssh", "config")
    try:
        text = open(cfg, "r", encoding="utf-8", errors="replace").read()
    except OSError:
        return info
    active = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("host "):
            aliases = line.split()[1:]
            active = alias in aliases
            continue
        if not active or " " not in line:
            continue
        key, val = line.split(None, 1)
        key = key.lower()
        val = val.strip()
        if key == "hostname":
            info["hostname"] = val
        elif key == "user":
            info["user"] = val
        elif key == "identityfile":
            info["identityfile"].append(os.path.expanduser(val.strip('"')))
    return info


def _paramiko_keys() -> list[str]:
    keys = []
    ssh_dir = os.path.join(os.path.expanduser("~"), ".ssh")
    for name in ("id_ed25519", "id_rsa", "wanyi_nx"):
        p = os.path.join(ssh_dir, name)
        if os.path.isfile(p) and p not in keys:
            keys.append(p)
    return keys


class SftpRemote:
    """Persistent SFTP session; reconnects lazily on error."""

    def __init__(self, host: str, relay_dir: str) -> None:
        self.alias = host
        info = _ssh_alias_info(host)
        self.hostname = info["hostname"]
        self.user = info["user"] or "nvidia"
        self.identityfile = info["identityfile"] or _paramiko_keys()
        self.dir = relay_dir.rstrip("/")
        self.outbox = f"{self.dir}/outbox"
        self.inbox = f"{self.dir}/inbox"
        self._ssh = None
        self._sftp = None
        self._connect()

    def _connect(self) -> None:
        import paramiko

        if self._ssh is not None and self._ssh.get_transport() is not None \
                and self._ssh.get_transport().is_active():
            return
        self._drop()
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        last_err: Exception | None = None
        for keyfile in self.identityfile or [None]:
            try:
                ssh.connect(self.hostname, username=self.user, key_filename=keyfile,
                            timeout=10.0, look_for_keys=False, allow_agent=False)
                break
            except Exception as exc:  # noqa: BLE001 - try next key
                last_err = exc
                ssh = paramiko.SSHClient()
                ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        else:
            raise RuntimeError(f"ssh auth failed for {self.alias}: {last_err}")
        sftp = ssh.open_sftp()
        for p in (self.outbox, self.inbox):
            try:
                sftp.stat(p)
            except IOError:
                try:
                    sftp.mkdir(p)
                except IOError:
                    pass
        self._ssh, self._sftp = ssh, sftp

    def _drop(self) -> None:
        for obj in (self._sftp, self._ssh):
            try:
                if obj is not None:
                    obj.close()
            except Exception:  # noqa: BLE001
                pass
        self._ssh = self._sftp = None

    def list_pending(self) -> list[str]:
        self._connect()
        inbox_names = set(self._sftp.listdir(self.inbox))
        out = []
        for name in self._sftp.listdir(self.outbox):
            if not REQ_RE.match(name):
                continue
            req_id = name[4:-5]
            if f"res_{req_id}.json" in inbox_names:
                continue
            out.append(req_id)
        out.sort()
        return out

    def read_request(self, req_id: str) -> dict | None:
        self._connect()
        try:
            with self._sftp.open(f"{self.outbox}/req_{req_id}.json", "r") as fh:
                return json.loads(fh.read().decode("utf-8"))
        except (OSError, IOError, json.JSONDecodeError):
            return None

    def write_response(self, req_id: str, payload: dict) -> None:
        self._connect()
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        tmp = f"{self.inbox}/res_{req_id}.json.tmp"
        final = f"{self.inbox}/res_{req_id}.json"
        with self._sftp.open(tmp, "wb") as fh:
            fh.write(data)
        # atomic-ish rename: the NX reader only looks for res_<id>.json
        try:
            self._sftp.posix_rename(tmp, final)
        except IOError:
            try:
                self._sftp.remove(final)
            except IOError:
                pass
            self._sftp.rename(tmp, final)

    def prune(self, max_age_min: float) -> None:
        if max_age_min <= 0:
            return
        self._connect()
        cutoff = time.time() - max_age_min * 60.0
        for folder in (self.outbox, self.inbox):
            try:
                attrs = self._sftp.listdir_attr(folder)
            except IOError:
                continue
            for a in attrs:
                name = a.filename
                stale = bool(REQ_RE.match(name)) or name.startswith("res_") or name.endswith(".tmp")
                if stale and a.st_mtime is not None and a.st_mtime < cutoff:
                    try:
                        self._sftp.remove(f"{folder}/{name}")
                    except IOError:
                        pass

    def close(self) -> None:
        self._drop()


def _remote_dir_guess(p: str) -> str:
    """Undo MSYS path rewriting of a POSIX --dir passed from Git Bash.

    E.g. ``C:/.../PortableGit/home/nvidia/x/relay`` -> ``/home/nvidia/x/relay``.
    """
    if ":" in p and "\\" not in p:
        for marker in ("/home/", "/mnt/", "/opt/", "/tmp/", "/root/"):
            idx = p.find(marker)
            if idx != -1:
                return p[idx:]
    return p


# ---------------------------------------------------------------------------
def _make_payload(req_id: str, res) -> dict:
    return {
        "id": req_id,
        "ok": bool(res.ok),
        "content": res.content,
        "error": res.error,
        "status": res.status,
        "attempts": res.attempts,
        "latency_ms": round(res.latency_ms, 1),
    }


async def run(args) -> None:
    settings = load_settings(args.config)
    base_url = os.environ.get(ENV_BASE) or settings.base_url
    model = os.environ.get(ENV_MODEL) or settings.model
    key = require_api_key(settings)
    api = DeepSeekAPI(base_url, model, key, timeout_s=settings.api_timeout_s,
                      max_tokens=settings.api_max_tokens, retries=settings.api_retries,
                      disable_thinking=getattr(settings, "api_disable_thinking", True))
    if args.ssh:
        print(f"[relay] base={base_url} model={model} ssh={args.ssh} dir={args.dir}", flush=True)
    else:
        print(f"[relay] base={base_url} model={model} dir={os.path.abspath(args.dir)}", flush=True)
        os.makedirs(os.path.join(args.dir, "outbox"), exist_ok=True)
        os.makedirs(os.path.join(args.dir, "inbox"), exist_ok=True)

    remote: SftpRemote | None = None
    if args.ssh:
        try:
            remote = SftpRemote(args.ssh, args.dir)
        except Exception as exc:  # noqa: BLE001
            print(f"[relay] ssh connect failed: {type(exc).__name__}: {exc}", flush=True)
            return

    last_prune = time.monotonic()
    while True:
        pending: list[tuple[str, dict]] = []
        try:
            if remote is not None:
                for req_id in remote.list_pending():
                    req = remote.read_request(req_id)
                    if req is not None:
                        pending.append((req_id, req))
            else:
                for req_id in _list_local(os.path.join(args.dir, "outbox"), os.path.join(args.dir, "inbox")):
                    req = _read_local(os.path.join(args.dir, "outbox"), req_id)
                    if req is not None:
                        pending.append((req_id, req))
        except Exception as exc:  # noqa: BLE001 - connection dropped, reconnect next poll
            print(f"[relay] poll failed: {type(exc).__name__}: {exc}", flush=True)
            if remote is not None:
                try:
                    remote._connect()
                except Exception as exc2:  # noqa: BLE001
                    print(f"[relay] reconnect failed: {type(exc2).__name__}: {exc2}", flush=True)
            await asyncio.sleep(max(args.poll, 0.5))
            continue

        for req_id, req in pending:
            res = await api.complete(
                req.get("messages", []),
                max_tokens=int(req.get("max_tokens", settings.api_max_tokens)),
                temperature=float(req.get("temperature", 0.2)),
            )
            payload = _make_payload(req_id, res)
            try:
                if remote is not None:
                    remote.write_response(req_id, payload)
                else:
                    _write_response_local(os.path.join(args.dir, "inbox"), req_id, payload)
            except Exception as exc:  # noqa: BLE001
                # The request stays unanswered in outbox; we drop it from this poll
                # and retry the API call + write-back on the next poll.
                print(f"[relay] {req_id} write-back failed: {type(exc).__name__}: {exc}", flush=True)
                if remote is not None:
                    try:
                        remote._connect()
                    except Exception:  # noqa: BLE001
                        pass
                continue
            if res.ok:
                created = float(req.get("created", 0.0) or 0.0)
                age = f" queued {max(0.0, time.time() - created):.1f}s" if created else ""
                print(f"[relay] {req_id} ok {res.latency_ms:.0f}ms{age}", flush=True)
            else:
                print(f"[relay] {req_id} FAIL {res.error[:140]}", flush=True)

        if time.monotonic() - last_prune > 60.0:
            last_prune = time.monotonic()
            if remote is not None:
                try:
                    remote.prune(args.max_age_min)
                except Exception:  # noqa: BLE001 - cleanup is best effort
                    pass

        if args.once:
            return
        await asyncio.sleep(args.poll)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="relay dir (NX path when --ssh given)")
    ap.add_argument("--ssh", default="", help="ssh host alias, e.g. nvidia-3; relay dir lives on the NX")
    ap.add_argument("--config", default="")
    ap.add_argument("--once", action="store_true", help="process one batch then exit")
    ap.add_argument("--poll", type=float, default=0.04)
    ap.add_argument("--max-age-min", type=float, default=10.0,
                    help="delete relay files older than this many minutes (0 disables)")
    args = ap.parse_args()
    if args.ssh:
        args.dir = _remote_dir_guess(args.dir)
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
