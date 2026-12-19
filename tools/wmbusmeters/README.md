# wmbusmeters — intégration dans PyPhantomSDR

PyPhantomSDR sait appeler **wmbusmeters** (https://github.com/wmbusmeters/wmbusmeters)
pour décoder les trames de TON compteur que son propre décodeur (en clair) ne sait pas
lire — notamment les formats propriétaires Diehl/IZAR et, avec TA clé fournie par le
gestionnaire (champ « Clé AES (gestionnaire) » du panneau Compteurs), les trames chiffrées
de ton compteur.

**wmbusmeters est un logiciel C++ externe, sous licence GPL v3** (copyleft) : il n'est PAS
inclus dans ce dépôt ni embarqué automatiquement dans PyPhantom.exe. Tu l'installes
toi-même ; PyPhantom le détecte tout seul.

## Détection automatique (rien à régler)
`find_wmbusmeters()` (dans `radiolab/wmbus.py`) cherche `wmbusmeters(.exe)` dans :
1. le champ « wmbusmeters » du panneau Compteurs (commande personnalisée, ex. `wsl wmbusmeters`) ;
2. le dossier de l'exécutable (`PyPhantom.exe`, ou `python -m pyphantom`) et `_internal` (PyInstaller) ;
3. la racine du dépôt et `tools/wmbusmeters/` ;
4. le répertoire courant ;
5. le **PATH**.

Le premier trouvé est utilisé. Le champ du panneau peut donc rester vide.

## Installation

### Windows
Il n'existe **pas de binaire Windows officiel** chez wmbusmeters. Trois options :

**1. WSL — le plus simple** (wmbusmeters ne fait ici que décoder la trame passée en
argument ; il n'a pas besoin du dongle, donc WSL suffit) :
```bat
wsl --install
wsl sudo apt update && wsl sudo apt install wmbusmeters
```
puis dans PyPhantom, champ « wmbusmeters » du panneau Compteurs = `wsl wmbusmeters`
(la commande peut avoir plusieurs mots ; PyPhantom la découpe correctement).

**2. Script d'aide** (double-clic ; la fenêtre reste ouverte à la fin grâce à `pause`) :
```bat
tools\\wmbusmeters\\fetch_wmbusmeters.bat
```
Le script : détecte `wmbusmeters.exe` déjà présent ici ou dans le PATH ; sinon télécharge
un binaire si tu fournis son URL (`set WMBUSMETERS_URL=https://.../wmbusmeters.zip` avant
de lancer) ; sinon rappelle les options, dont la compilation MSYS2/MinGW :
```bat
pacman -S mingw-w64-x86_64-toolchain make autoconf automake libtool
rem puis dans le dépôt cloné :  ./configure && make
rem copier build/.../release/wmbusmeters.exe ici (tools\\wmbusmeters\\) ou à côté de PyPhantom.exe
```

**3. Binaire précompilé ailleurs** : `set WMBUSMETERS_URL=https://.../wmbusmeters.zip`
puis `tools\\wmbusmeters\\fetch_wmbusmeters.bat` (le zip doit contenir `wmbusmeters.exe`
à la racine).

### Linux / macOS
```sh
sudo apt install wmbusmeters        # ou : brew install wmbusmeters
# ou depuis les sources : git clone https://github.com/wmbusmeters/wmbusmeters && ./configure && make
```

## Utilisation dans PyPhantom
Panneau « Compteurs » : indique ton compteur (ex. `H25IA 026443`), coche « Lire mon
compteur », règle 868,95 MHz à 2,5 MS/s sans décimation. Les trames de ton compteur sont
automatiquement transmises à wmbusmeters (`--format=json <trame> MonCompteur auto <id> [--key=TA_CLE|NOKEY]`)
et l'index apparaît dans le tableau (« lu par wmbusmeters »).
