@echo off
chcp 65001 > nul
cd /d "%~dp0"
if not exist .venv (
  py -m venv .venv
  call .venv\Scripts\activate
  python -m pip install --upgrade pip
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate
)
python -m src.ml_pilot
python -m unittest discover tests
echo.
echo Готово. Отчёты: папка reports, файлы ml_pilot_report_era5.md и ml_pilot_report_nasa.md
pause
