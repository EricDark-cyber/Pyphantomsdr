@echo off
rem Fabrique PyPhantom.exe : un dossier autonome qui fonctionne sans installer Python.
rem A lancer sur un PC ou PyPhantom fonctionne deja (Python, les bibliotheques, CMake et Visual Studio installes).
rem Tous les modules C++ de cpp_dsp sont compiles puis essayes un par un ; a la fin, l'exe se controle lui-meme.
cd /d "%~dp0"
rem Meme Python que PyPhantom.bat : un module C++ compile pour une autre version de Python serait ignore sans rien dire.
set "PY=python"
if exist ".venv39\Scripts\python.exe" set "PY=%~dp0.venv39\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
"%PY%" -m pip install --upgrade pyinstaller
if errorlevel 1 goto erreur

if exist "cpp_dsp\build\CMakeCache.txt" goto compiler
echo Premiere fabrication : preparation de cpp_dsp\build.
"%PY%" -m pip install pybind11
if errorlevel 1 goto erreur
"%PY%" -m pybind11 --cmakedir > "%TEMP%\pyphantom_pybind.txt"
set /p PYBIND=<"%TEMP%\pyphantom_pybind.txt"
"%PY%" -c "import sys; print(sys.executable)" > "%TEMP%\pyphantom_python.txt"
set /p PYEXE=<"%TEMP%\pyphantom_python.txt"
cmake -S cpp_dsp -B cpp_dsp\build -DCMAKE_BUILD_TYPE=Release "-Dpybind11_DIR=%PYBIND%" "-DPYTHON_EXECUTABLE=%PYEXE%" "-DPython_EXECUTABLE=%PYEXE%"
if errorlevel 1 goto erreur

:compiler
cmake --build cpp_dsp\build --config Release --parallel 1
if errorlevel 1 goto erreur
cmake --build cpp_dsp\build --config Release --target sdr_dsp_tetra --parallel 1
if errorlevel 1 goto erreur
set "PYTHONPATH=%~dp0cpp_dsp\build\Release;%~dp0cpp_dsp\build"
set "PYTHONIOENCODING=utf-8"
chcp 65001 >nul
"%PY%" -m radiolab.selfcheck
if errorlevel 1 (
    echo Un module C++ manque ou n'est pas fait pour ce Python : le programme le remplacerait par du Python, plus lent.
    echo Effacez le dossier cpp_dsp\build puis relancez ce fichier : il sera recree pour le bon Python.
    goto erreur
)
set "PYTHONPATH="

"%PY%" -m PyInstaller --noconfirm --clean PyPhantom.spec
if errorlevel 1 goto erreur
rem Les DLL de l'Airspy R2 doivent se trouver a cote de PyPhantom.exe (et dans _internal
rem avec PyInstaller 6+, qui regroupe tout sauf l'exe dans _internal).
for %%F in (airspy.dll libusb-1.0.dll pthreadVC2.dll pthreadVCE2.dll libwinpthread-1.dll) do (
  if exist "%%F" copy /y "%%F" "dist\PyPhantom\" >nul
  if exist "dist\PyPhantom\_internal" if exist "%%F" copy /y "%%F" "dist\PyPhantom\_internal\" >nul
)
rem wmbusmeters (GPL v3, EXTERNE) n'est embarque que si TU l'as place la (tools\wmbusmeters\fetch_wmbusmeters.bat) :
rem embarquer un binaire GPL v3 t'oblige a fournir son source (offre ecrite) - voir tools\wmbusmeters\README.md.
if exist "tools\wmbusmeters\wmbusmeters.exe" copy /y "tools\wmbusmeters\wmbusmeters.exe" "dist\PyPhantom\" >nul

rem L'exe charge lui-meme chaque module C++ et chaque decodeur, et ecrit ce qu'il a trouve.
if exist "dist\verification.txt" del "dist\verification.txt"
start "" /wait "dist\PyPhantom\PyPhantom.exe" --verifier "%~dp0dist\verification.txt"
set "VERDICT=%errorlevel%"
if exist "dist\verification.txt" type "dist\verification.txt"
if not exist "dist\verification.txt" echo PyPhantom.exe ne s'est pas lance.
if not exist "dist\verification.txt" goto erreur
if not "%VERDICT%"=="0" (
    echo L'exe est fabrique, mais il est incomplet : voir les lignes MANQUE ci-dessus.
    goto erreur
)
echo.
echo Termine : le dossier dist\PyPhantom contient PyPhantom.exe.
echo Copier ce dossier entier sur l'autre PC (le pilote WinUSB de l'Airspy doit y etre installe, voir Zadig).
pause
exit /b 0
:erreur
echo.
echo La fabrication a echoue : lire les messages ci-dessus.
pause
exit /b 1
