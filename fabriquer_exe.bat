@echo off
rem Fabrique PyPhantom.exe : un dossier autonome qui fonctionne sans installer Python.
rem A lancer une fois, sur un PC ou PyPhantom fonctionne deja (Python et les bibliotheques installes).
cd /d "%~dp0"
python -m pip install --upgrade pyinstaller
if errorlevel 1 goto erreur
if not exist "cpp_dsp\build\Release\*.pyd" (
    if not exist "cpp_dsp\build\*.pyd" (
        echo Aucun module C++ compile. Compilez cpp_dsp d'abord.
        goto erreur
    )
)
python -m PyInstaller --noconfirm --clean PyPhantom.spec
if errorlevel 1 goto erreur
rem Les DLL de l'Airspy R2 doivent se trouver a cote de PyPhantom.exe (et dans _internal
rem avec PyInstaller 6+, qui regroupe tout sauf l'exe dans _internal).
for %%F in (airspy.dll libusb-1.0.dll pthreadVC2.dll pthreadVCE2.dll libwinpthread-1.dll) do (
  if exist "%%F" copy /y "%%F" "dist\PyPhantom\" >nul
  if exist "dist\PyPhantom\_internal" if exist "%%F" copy /y "%%F" "dist\PyPhantom\_internal\" >nul
)
rem wmbusmeters (GPL v3, EXTERNE) n'est embarque que si TU l'as place la (tools\wmbusmeters\fetch_wmbusmeters.bat) :
rem embarquer un binaire GPL v3 t'oblige a fournir son source (offre ecrite) — voir tools\wmbusmeters\README.md.
if exist "tools\wmbusmeters\wmbusmeters.exe" copy /y "tools\wmbusmeters\wmbusmeters.exe" "dist\PyPhantom\" >nul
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
