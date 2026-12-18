#!/bin/bash
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  pip install -r requirements.txt
else
  source .venv/bin/activate
fi
python -m src.ml_pilot
python -m unittest discover tests
echo "Готово. Отчёты: папка reports (ml_pilot_report_era5.md, ml_pilot_report_nasa.md)"
