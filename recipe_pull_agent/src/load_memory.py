from __future__ import annotations

import json
from pathlib import Path

MEMORY_PATH = Path(__file__).resolve().parents[1] / "src/memory.json"

def load_memory(state: dict, path: Path = MEMORY_PATH) -> dict:
    taste = ""
    sauces: list[str] = []
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        raw_taste = data.get("taste") or ""
        taste = raw_taste.strip() if isinstance(raw_taste, str) else str(raw_taste).strip()
        raw_sauces = data.get("sauces") or []
        if isinstance(raw_sauces, list):
            sauces = [str(item).strip() for item in raw_sauces if str(item).strip()]
    state["taste"] = taste
    state["sauces"] = sauces
    return state