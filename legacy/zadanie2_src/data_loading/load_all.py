"""Полная загрузка сырых погодных данных: NASA POWER, ERA5, контрольная станция."""
from __future__ import annotations

import argparse
import sys

from src.data_loading import meteo_ru, nasa_power, open_meteo, pogodaiklimat


def main() -> int:
    parser = argparse.ArgumentParser(description="Скачать все погодные данные")
    parser.add_argument("--force", action="store_true", help="перекачать существующие файлы")
    args = parser.parse_args()

    nasa_power.download_all(force=args.force)
    open_meteo.download_all(force=args.force)
    meteo_ru.main()
    pogodaiklimat.download_checks(force=args.force)
    print("Загрузка завершена.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
