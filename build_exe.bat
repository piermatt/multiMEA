@echo off
rem Build "multiMEA" as a Windows exe (folder build) in a clean virtual environment.
rem Why a clean venv: the global Python 3.11.9 has NumPy 2.x with an old SciPy compiled for NumPy 1.x,
rem which makes PyInstaller crash with "_ARRAY_API not found".
cd /d "%~dp0"

if not exist .buildenv (
    py -3.12 -m venv .buildenv || goto :err
    .buildenv\Scripts\python -m pip install "numpy<2.3" scipy matplotlib PyWavelets PyQt5 pyinstaller || goto :err
)

.buildenv\Scripts\python -m PyInstaller --noconfirm --clean --windowed --name multiMEA ^
  --distpath dist --workpath build --specpath build --paths . ^
  --exclude-module tkinter --exclude-module PyQt6 --exclude-module PySide6 --exclude-module PySide2 ^
  --exclude-module IPython --exclude-module pytest run_gui.py || goto :err

echo.
echo Done: dist\multiMEA\multiMEA.exe  (keep the whole multiMEA folder together)
exit /b 0

:err
echo Build failed.
exit /b 1
