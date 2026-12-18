"""Манифест сырых выгрузок: источник, URL, дата скачивания, единицы."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from src.config import MANIFEST_PATH


def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {"downloads": []}


def save_manifest(manifest: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def upsert_download(entry: dict) -> None:
    """Добавляет запись о выгрузке; старая запись того же файла заменяется."""
    manifest = load_manifest()
    entry = {
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **entry,
    }
    manifest["downloads"] = [
        item
        for item in manifest["downloads"]
        if not (
            item.get("source_id") == entry["source_id"]
            and item.get("region_slug") == entry["region_slug"]
        )
    ]
    manifest["downloads"].append(entry)
    save_manifest(manifest)


def latest_download_by_source() -> dict[int, str]:
    """Дата последней выгрузки по каждому source_id (YYYY-MM-DD)."""
    result: dict[int, str] = {}
    for item in load_manifest()["downloads"]:
        source_id = item.get("source_id")
        date = str(item.get("downloaded_at", ""))[:10]
        if source_id is not None and date:
            result[source_id] = max(result.get(source_id, ""), date)
    return result
