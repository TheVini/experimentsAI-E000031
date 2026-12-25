"""Append one JSON line per run to logs/runs.jsonl (stdlib + torch)."""
import json, subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch

LOG = Path(__file__).resolve().parents[1] / "logs" / "runs.jsonl"


def _sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def start_info():
    free, total = torch.cuda.mem_get_info()
    return {
        "start": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "free_vram_mib_at_start": round(free / 2**20),
        "total_vram_mib": round(total / 2**20),
        "git_hash": _sh("git", "rev-parse", "--short", "HEAD"),
        "git_dirty": bool(_sh("git", "status", "--porcelain", "--", ".")),
    }


def write(record: dict):
    record["end"] = datetime.now(timezone.utc).isoformat()
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
