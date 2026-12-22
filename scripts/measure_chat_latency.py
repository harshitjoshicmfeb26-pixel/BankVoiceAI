"""
Measure per-message /api/chat latency and per-LLM-call timing against a running local server.

Never prints passwords, tokens, or secrets.
Usage:
    python scripts/measure_chat_latency.py --base-url http://127.0.0.1:8001 --log-file path/to/uvicorn.log
"""

import argparse
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
import urllib.error
import urllib.request

TEST_MESSAGES = [
    ("what is my balance", False),
    ("show my last 5 transactions", False),
    ("send 200 to alice", True),
    ("send ₹1.50 to alice", True),
    ("what are the FD interest rates", False),
    ("branch timings", False),
    ("my fd details", False),
    ("hello", False),
    ("mera balance kitna hai", False),
    ("send 100.005 to alice", False),
]

_LLM_CALL_RE = re.compile(
    r"LLM call node=(\S+) model=(\S+) latency_ms=([0-9]+(?:\.[0-9]+)?)"
)
_CHAT_COMPLETED_RE = re.compile(
    r"Chat /api/chat completed user=\S+ agent=(.+?) models=\[(.*?)\] total_latency_ms=([0-9]+(?:\.[0-9]+)?)"
)
_FAST_PATH_RE = re.compile(
    r"Chat fast_path=(hit|miss) reason=(\S+)"
)


def _http_json(url: str, payload: dict, token: str | None = None, timeout: float = 60.0) -> tuple[int, dict]:
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(raw)
        except Exception:
            data = {"detail": raw}
        return err.code, data


def _read_log_chunk(log_path: Path | None, offset: int) -> tuple[str, int]:
    if not log_path or not log_path.exists():
        return "", offset
    with log_path.open("r", encoding="utf-8", errors="replace") as fh:
        fh.seek(offset)
        chunk = fh.read()
        new_offset = fh.tell()
    return chunk, new_offset


def measure(base_url: str, username: str, password: str, log_path: Path | None, json_out: Path | None) -> list[dict]:
    base = base_url.rstrip("/")
    status, login_data = _http_json(
        f"{base}/api/login",
        {"username": username, "password": password},
    )
    if status != 200 or not login_data.get("token"):
        raise RuntimeError(f"Login failed for benchmark user (HTTP {status}).")

    token = login_data["token"]
    rows: list[dict] = []

    log_offset = log_path.stat().st_size if (log_path and log_path.exists()) else 0

    try:
        for idx, (message, cancel_if_pending) in enumerate(TEST_MESSAGES, start=1):
            if log_path and log_path.exists():
                log_offset = log_path.stat().st_size

            t0 = time.perf_counter()
            chat_status, chat_data = _http_json(
                f"{base}/api/chat",
                {"username": username, "message": message, "language": "en-IN"},
                token=token,
                timeout=90.0,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            # Give uvicorn logging handler a brief moment to flush lines to disk
            time.sleep(0.05)
            log_chunk, log_offset = _read_log_chunk(log_path, log_offset)

            llm_calls = [
                {"node": m.group(1), "model": m.group(2), "latency_ms": float(m.group(3))}
                for m in _LLM_CALL_RE.finditer(log_chunk)
            ]
            completed_match = _CHAT_COMPLETED_RE.search(log_chunk)
            fast_match = _FAST_PATH_RE.search(log_chunk)

            agent_name = chat_data.get("active_agent") or (completed_match.group(1) if completed_match else "-")
            fast_path_info = f"{fast_match.group(1)}:{fast_match.group(2)}" if fast_match else "-"

            pending_id = chat_data.get("pending_id")
            if cancel_if_pending and chat_data.get("pending_transfer") and pending_id:
                _http_json(
                    f"{base}/api/transfers/cancel",
                    {"pending_id": pending_id},
                    token=token,
                )

            rows.append(
                {
                    "index": idx,
                    "message": message,
                    "status": chat_status,
                    "total_ms": round(elapsed_ms, 1),
                    "agent": agent_name,
                    "fast_path": fast_path_info,
                    "pending_transfer": bool(chat_data.get("pending_transfer")),
                    "llm_calls": llm_calls,
                }
            )
    finally:
        _http_json(f"{base}/api/logout", {}, token=token)

    print(f"\nBenchmark user: {username} | Base URL: {base}")
    print("-" * 120)
    print(f"{'#':>2} | {'Message':<30} | {'HTTP':>4} | {'Total ms':>9} | {'Agent':<26} | {'LLM Calls'}")
    print("-" * 120)
    for r in rows:
        calls_str = (
            ", ".join(f"{c['node']}:{c['model']}({c['latency_ms']:.1f}ms)" for c in r["llm_calls"])
            if r["llm_calls"]
            else "none (0 LLM calls)"
        )
        fp_suffix = f" [{r['fast_path']}]" if r["fast_path"] != "-" else ""
        print(
            f"{r['index']:>2} | {r['message']:<30} | {r['status']:>4} | {r['total_ms']:>9.1f} | "
            f"{str(r['agent'])[:26]:<26} | {calls_str}{fp_suffix}"
        )

    totals = [r["total_ms"] for r in rows]
    med_ms = statistics.median(totals)
    worst_ms = max(totals)
    worst_row = max(rows, key=lambda x: x["total_ms"])
    print("-" * 120)
    print(
        f"Summary: count={len(rows)} | median={med_ms:.1f} ms | "
        f"worst={worst_ms:.1f} ms ({worst_row['message']})"
    )

    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps(
                {
                    "summary": {
                        "count": len(rows),
                        "median_ms": round(med_ms, 1),
                        "worst_ms": round(worst_ms, 1),
                        "worst_message": worst_row["message"],
                    },
                    "rows": rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return rows


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Measure BankVoiceAI /api/chat latency")
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--username", default=os.getenv("BENCH_USERNAME", "bob"))
    parser.add_argument("--password", default=os.getenv("BENCH_PASSWORD", "password123"))
    parser.add_argument("--log-file", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    measure(args.base_url, args.username, args.password, args.log_file, args.json_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
