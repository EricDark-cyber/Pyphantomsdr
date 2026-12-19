@echo off
rem Recupere wmbusmeters (GPL v3, EXTERNE : non embarque par defaut dans PyPhantom.exe).
rem Le script ne fait rien tout seul sans indication : il detecte d'abord, telecharge
rem si on lui donne WMBUSMETERS_URL, sinon explique les options. La fenetre RESTE
rem OUVERTE a la fin (pause) quand on double-clique dessus.
cd /d "%~dp0"
echo === Installation de wmbusmeters (externe, GPL v3) ===
echo.

rem 1) deja la ?
if exist wmbusmeters.exe (
    echo [OK] wmbusmeters.exe est deja ici (tools\wmbusmeters\) : PyPhantom le detecte automatiquement.
    goto fin
)
where wmbusmeters >nul 2>nul
if not errorlevel 1 (
    echo [OK] wmbusmeters est deja dans le PATH : PyPhantom le detecte automatiquement.
    goto fin
)
where wsl >nul 2>nul
if not errorlevel 1 (
    echo [INFO] WSL est disponible sur ce PC : c'est l'option la plus simple,
    echo        wsl --install   puis   wsl sudo apt update ^&^& wsl sudo apt install wmbusmeters
    echo        et dans PyPhantom, champ "wmbusmeters" du panneau Compteurs = wsl wmbusmeters
    echo.
)

rem 2) telechargement d'un binaire fourni (pas de binaire Windows officiel chez wmbusmeters)
if defined WMBUSMETERS_URL (
    echo Telechargement de %WMBUSMETERS_URL% ...
    powershell -NoProfile -Command "Invoke-WebRequest -Uri '%WMBUSMETERS_URL%' -OutFile wmbusmeters_dl.zip" || goto erreur
    powershell -NoProfile -Command "Expand-Archive -Force wmbusmeters_dl.zip ." || goto erreur
    del /q wmbusmeters_dl.zip 2>nul
    if exist wmbusmeters.exe (
        echo [OK] tools\wmbusmeters\wmbusmeters.exe present : detecte automatiquement par PyPhantom.
        goto fin
    )
    echo Le zip ne contenait pas wmbusmeters.exe a la racine : deplace-le dans ce dossier.
    goto fin
)

rem 3) sinon : les 3 options, en clair
echo wmbusmeters n'est ni ici, ni dans le PATH, et WMBUSMETERS_URL n'est pas renseigne.
echo Il n'existe pas de binaire Windows officiel : 3 options :
echo.
echo  [1] WSL (le plus simple sous Windows) :
echo        wsl --install
echo        wsl sudo apt update ^&^& wsl sudo apt install wmbusmeters
echo        puis champ "wmbusmeters" = wsl wmbusmeters dans le panneau Compteurs de PyPhantom
echo.
echo  [2] Binaire precompile ailleurs :  set WMBUSMETERS_URL=https://.../wmbusmeters.zip
echo        puis relance ce fichier .bat
echo.
echo  [3] Compilation MSYS2/MinGW (voir README.md de ce dossier) :
echo        pacman -S mingw-w64-x86_64-toolchain make autoconf automake libtool
echo        git clone https://github.com/wmbusmeters/wmbusmeters.git
echo        cd wmbusmeters ^&^& ./configure ^&^& make
echo        copy build\x86_64-pc-mingw32\release\wmbusmeters.exe  ici (tools\wmbusmeters\)
echo.
echo Rappel GPL v3 : si tu embarques wmbusmeters.exe dans dist\PyPhantom, fournis le
source ou une offre ecrite (copyleft) - c'est ton choix de distribution, pas celui du projet.
goto fin

:erreur
echo Echec du telechargement.
pause
exit /b 1

:fin
echo.
pause
exit /b 0
