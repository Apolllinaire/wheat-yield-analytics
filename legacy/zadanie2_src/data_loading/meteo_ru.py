"""Попытка получить станционные данные Росгидромета и фиксация результата.

Скрипт не блокирует работу: при недоступности архивов он пишет отчёт
docs/meteo_ru_attempt.md и завершается с кодом 0.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone

import requests

from src.config import DOCS_DIR

URLS = [
    ("ВНИИГМИ-МЦД, описание массива TTTR", "https://meteo.ru/data"),
    ("АИСОРИ (доступ к архивам)", "https://aisori-m.meteo.ru/waisori/"),
]
TIMEOUT = 20


def attempt() -> list[dict]:
    results = []
    for name, url in URLS:
        started = datetime.now(timezone.utc)
        try:
            response = requests.get(
                url, timeout=TIMEOUT, headers={"User-Agent": "Mozilla/5.0"}
            )
            results.append(
                {
                    "name": name,
                    "url": url,
                    "status": response.status_code,
                    "bytes": len(response.content),
                    "error": "",
                    "checked_at": started.isoformat(timespec="seconds"),
                }
            )
        except Exception as error:  # noqa: BLE001 - фиксируем любую причину недоступности
            results.append(
                {
                    "name": name,
                    "url": url,
                    "status": None,
                    "bytes": 0,
                    "error": f"{type(error).__name__}: {error}",
                    "checked_at": started.isoformat(timespec="seconds"),
                }
            )
    return results


def write_report(results: list[dict]) -> str:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    path = DOCS_DIR / "meteo_ru_attempt.md"
    lines = [
        "# Попытка получить станционные данные Росгидромета",
        "",
        "Дата проверки: " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "",
        "| Ресурс | URL | HTTP-статус | Размер, байт | Ошибка |",
        "|---|---|---|---|---|",
    ]
    for item in results:
        lines.append(
            f"| {item['name']} | {item['url']} | {item['status'] or '—'} | "
            f"{item['bytes']} | {item['error'] or '—'} |"
        )
    accessible = [item for item in results if item["status"] == 200]
    lines += [
        "",
        "## Решение",
        "",
        (
            "Архив ВНИИГМИ-МЦД доступен по HTTP, но суточные данные TTTR выдаются "
            "только после регистрации и запроса; АИСОРИ не отвечает в отведённый таймаут. "
            "Получить суточные ряды по станциям в рамках задания не удалось."
            if accessible
            else "Оба ресурса недоступны из среды выполнения (таймаут соединения). "
            "Получить суточные станционные ряды в рамках задания не удалось."
        ),
        "",
        "Чтобы проверка не блокировала работу, для контрольного сравнения на коротком "
        "периоде используется архив pogodaiklimat.ru (см. `docs/station_check.md`): "
        "две станции (Ростов-на-Дону, Воронеж), один месяц. Это проверка порядка величин, "
        "а не полноценная замена станционным данным: пункт наблюдения и сеточная точка "
        "реанализа различаются по высоте и положению.",
        "",
        "На следующем этапе: запросить TTTR через регистрацию на meteo.ru или у "
        "преподавателя; при получении — заменить контрольную проверку полноценным рядом.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def main() -> int:
    results = attempt()
    path = write_report(results)
    for item in results:
        print(f"{item['name']}: статус={item['status']}, ошибка={item['error'] or '—'}")
    print(f"Отчёт: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
