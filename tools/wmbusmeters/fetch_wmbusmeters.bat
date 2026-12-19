@echo off
rem Recupere l'executable wmbusmeters (GPL v3, EXTERNE : non embarque par defaut dans PyPhantom).
rem 1) deja dans le PATH ?  2) WMBUSMETERS_URL renseigne -> telecharge le zip ici.
rem 3) sinon affiche la compilation MSYS2/MinGW (voir README.md de ce dossier).
cd /d "%~dp0"
where wmbusmeters >nul 2>nul
if not errorlevel 1 (
    echo wmbusmeters trouve dans le PATH. Rien a faire.
    exit /b 0
)
if defined WMBUSMETERS_URL (
    echo Telechargement de %WMBUSMETERS_URL% ...
    powershell -NoProfile -Command "Invoke-WebRequest -Uri '%WMBUSMETERS_URL%' -OutFile wmbusmeters_dl.zip" || goto erreur
    powershell -NoProfile -Command "Expand-Archive -Force wmbusmeters_dl.zip ." || goto erreur
    del /q wmbusmeters_dl.zip 2>nul
    if exist wmbusmeters.exe (
        echo OK : tools\wmbusmeters\wmbusmeters.exe present (detecte automatiquement par PyPhantom).
        exit /b 0
    )
    echo Le zip ne contenait pas wmbusmeters.exe a la racine : deplace-le ici.
    exit /b 0
)
echo wmbusmeters absent du PATH et WMBUSMETERS_URL non renseigne.
echo.
echo  - Pour utiliser un binaire existant, lance d'abord :
echo        set WMBUSMETERS_URL=https://exemple/wmbusmeters.zip
echo  - Sinon, compilation sous MSYS2/MinGW (voir README.md) :
echo        pacman -S mingw-w64-x86_64-toolchain make autoconf automake libtool
echo        git clone https://github.com/wmbusmeters/wmbusmeters.git
echo        cd wmbusmeters ^&^& ./configure ^&^& make
echo        copy build\x86_64-pc-mingw32\release\wmbusmeters.exe  ..\tools\wmbusmeters\
echo Rappel : wmbusmeters est GPL v3. Si tu l'embarques dans dist\PyPhantom, fournis le source (offre ecrite).
exit /b 1
:erreur
echo Echec du telechargement.
exit /b 1
