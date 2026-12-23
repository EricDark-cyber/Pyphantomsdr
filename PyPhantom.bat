@echo off
rem Lance PyPhantom SDR (double-clic). Python 3.9+ 64 bits doit etre installe.
rem
rem   PyPhantom.bat                                  -> interface RadioLab (par defaut)
rem   PyPhantom.bat --ui pyphantom                   -> interface PyPhantom moderne (facon OpenWebRX)
rem   PyPhantom.bat --iq enregistrement.cf32 --rate 2500000
rem
rem Utilise .venv s'il existe (voir README), sinon .venv39, sinon le python du PATH.
cd /d "%~dp0"
set "PYTHONPATH=%~dp0cpp_dsp\build\Release;%~dp0cpp_dsp\build;%PYTHONPATH%"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m pyphantom %*
) else if exist ".venv39\Scripts\python.exe" (
    ".venv39\Scripts\python.exe" -m pyphantom %*
) else (
    python -m pyphantom %*
)
if errorlevel 1 pause
