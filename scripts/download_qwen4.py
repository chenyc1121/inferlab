#!/usr/bin/env python3
"""High-speed, resumable downloader for Qwen/Qwen4-35B-A3B onto /mnt/zhitai."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
LOCAL_DIR = ROOT_DIR / "weights" / "Qwen4-35B-A3B"
CACHE_DIR = ROOT_DIR / "weights" / ".hf_cache"

os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# Use direct domestic mirror by default (avoids slow/flaky overseas HTTP proxy SSL EOFs)
if os.environ.get("USE_PROXY") != "1":
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    for k in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ]:
        os.environ.pop(k, None)

from huggingface_hub import snapshot_download  # noqa: E402


def verify_all_shards() -> tuple[bool, list[str]]:
    idx_file = LOCAL_DIR / "model.safetensors.index.json"
    if not idx_file.exists():
        return False, ["model.safetensors.index.json"]
    index = json.loads(idx_file.read_text())
    shards = sorted(set(index["weight_map"].values()))
    missing = [
        s for s in shards if not (LOCAL_DIR / s).exists() or (LOCAL_DIR / s).stat().st_size < 1024
    ]
    return len(missing) == 0, missing


def main() -> int:
    repo_id = "Qwen/Qwen4-35B-A3B"
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    print(f"[Downloader] Endpoint : {endpoint}", flush=True)
    print(f"[Downloader] Target   : {LOCAL_DIR}", flush=True)

    max_attempts = 20
    for attempt in range(1, max_attempts + 1):
        try:
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(LOCAL_DIR),
                max_workers=4,
            )
            ok, missing = verify_all_shards()
            if ok:
                print(
                    f"[SUCCESS] All 33 safetensors shards & config files ready in {LOCAL_DIR}!",
                    flush=True,
                )
                return 0
            print(f"[Attempt {attempt}] Still missing shards: {missing}", flush=True)
        except Exception as exc:
            wait_s = min(30, 3 * attempt)
            print(
                f"[Attempt {attempt}/{max_attempts}] {type(exc).__name__}: {exc}\n"
                f"  Resuming in {wait_s}s...",
                flush=True,
            )
            time.sleep(wait_s)

    ok, missing = verify_all_shards()
    if not ok:
        print(f"[ERROR] Incomplete download; missing: {missing}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
