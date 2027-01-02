# PyPhantom SDR

Récepteur SDR logiciel en **Python pur pour Windows**, inspiré de
[PhantomSDR-Plus](https://github.com/sv1btl/PhantomSDR-Plus) et basé sur le **port complet
de [RadioLab 0.15](https://github.com/EricDark-cyber/RadioLab)** (package `radiolab/` :
spectre + cascade cliquables, zoom, plan de bandes coloré, scanner, VFO B, TimeShift,
AM synchrone, anti-bruit NB/NR/ANF, rigctl Hamlib sur 127.0.0.1:4532 pour Gpredict/WSJT-X,
décodeurs : FT8/FT4, NAVTEX, WSPR, PSK31/63, RTTY,
morse, packet AX.25/APRS, SSTV, fax météo, Hellschreiber, ADS-B/ModeS+CPR, AIS, ACARS, HFDL,
lecture de son propre compteur d'eau (wireless M-Bus),
POCSAG/DCS, CTCSS, RDS, TETRA, DCF77/Allouis… ; météo aviation METAR, SIGMET et AIRMET, repérée
dans leur texte).

Le **Airspy R2 est piloté en ctypes directement sur `airspy.dll`** (fournie à la racine du
dépôt avec `libusb-1.0.dll` et `pthreadVC2.dll`) : **aucune installation de PothosSDR /
SoapySDR n'est nécessaire**. L'accès SoapySDR (autres récepteurs : RTL-SDR, HackRF…) reste
disponible en option via `pyphantom/device.py`.

Architecture : **PySide6** (GUI Qt native Windows) + **numpy** (DSP) + **pyqtgraph**
(spectre/waterfall) + **sounddevice** (audio).


```
pyphantom/
├── pyphantom/
│   ├── __main__.py        # point d'entrée : python -m pyphantom
│   ├── device.py          # SoapySDR (matériel) + IqFileSource (fichier .cf32)
│   ├── dsp.py             # démodulateurs AM/FM/SSB/CW, spectre, S-mètre, AGC, squelch
│   ├── filters.py         # filtres en flux : RIF, DDC polyphase, mixer, resampling
│   ├── audio.py           # sortie audio temps réel
│   ├── recorder.py        # enregistrements IQ (.cf32) et audio (.wav)
│   ├── bookmarks.py       # favoris (JSON : fréquence, nom, mode)
│   ├── config.py          # réglages persistants (%APPDATA%\PyPhantom)
│   ├── ft8/               # décodeur FT8/FT4 intégré (LDPC + CRC-14 + unpack WSJT-X)
│   ├── spectrum.py        # fenêtres d'analyse + spectre/zoom (utilisé aussi par filters.py)
│   ├── decoders/          # décodeurs : ADS-B/ModeS+CPR, AIS(GMSK), Olivia/Contestia, PSK31, RTTY, WSPR, packet AX.25, SSTV/fax/Hell (PNG), TETRA, POCSAG/DCS, CTCSS, RDS, SIGMET, DCF77/Allouis, FEC, EKF, AudioFX, réduction de bruit (noise blanker, Kalman, NLMS, NR spectrale), Receiver complet
│   └── gui/               # ANCIENNE interface (bibliothèque pyphantom conservée telle quelle,
│                          #  non utilisée au lancement : l'UI active est radiolab/gui.py)
├── tests/test_dsp.py      # tests hors-ligne du DSP (signaux synthétiques)
├── tests/test_filters.py  # tests des filtres en flux (équivalence morcelé / d'un coup)
├── tests/test_ft8.py      # tests du décodeur FT8 (aller-retour audio 8-FSK complet)
├── tests/test_decoders.py # tests des décodeurs (CRC, CPR, AIS, POCSAG/DCS, CTCSS, ADS-B...)
├── tools/make_demo_iq.py  # génère un fichier IQ de démonstration
└── tools/make_wmbus_demo.py  # capture de démonstration « Compteurs » (compteurs fictifs)
```

## Installation sous Windows

1. **Python 3.9 ou plus récent, 64 bits** (python.org) — cochez « Add python.exe to PATH ».
   `python --version` doit afficher 3.9+ **64-bit** (3.9.12 convient ; `airspy.dll` est en 64 bits,
   un Python 32 bits ne pourrait pas la charger). Le code du dépôt est compatible 3.9
   (vérifié : aucun `match`, aucune union `X | Y` évaluée). pip choisira automatiquement les
   versions compatibles (numpy ≤2.2, PySide6 6.8.x, pyqtgraph 0.13.x sur un 3.9).
2. Dans un terminal (`Win + R`, `cmd`), à la racine du dépôt téléchargé :
   ```bat
   python -m venv .venv
   .venv\Scripts\activate
   python -m pip install -r requirements.txt
   ```
   (Gardez `.venv` en dehors du dossier téléchargé depuis GitHub : le ZIP de la branche
   est remplacé à chaque téléchargement.)
3. **Pilote du dongle** : avec [Zadig](https://zadig.akeo.ie/), remplacez le pilote USB
   de l'Airspy R2 par **WinUSB**. Fermez SDR# (un seul logiciel peut ouvrir l'Airspy).
   Aucun autre logiciel n'est requis : `airspy.dll` (64 bits), `libusb-1.0.dll` et
   `pthreadVC2.dll` sont **déjà fournis à la racine du dépôt** et chargés par ctypes
   (`radiolab/sources/airspy.py`) — pas besoin de PothosSDR/SoapySDR.
   *Optionnel* : pour d'autres récepteurs (RTL-SDR, HackRF…) via SoapySDR, installez
   PothosSDR et utilisez un venv **Python 3.9** (`.venv39`, bindings cp39 de PothosSDR
   2021) ; voir `pyphantom/device.py`.
4. Lancez (double-clic ou terminal) :
   ```bat
   PyPhantom.bat
   rem ou : python -m pyphantom
   ```
   Cliquez sur **▶ Airspy**, cochez **SpyVerter** (+120 MHz) et **Bias-tee** si besoin.
   L'interface lancée par défaut est **celle de RadioLab 0.15** (`radiolab/gui.py`) ;
   pour l'interface PyPhantom moderne (thème façon OpenWebRX) : `python -m pyphantom --ui pyphantom`.

## Airspy R2 + Spyverter (HF 0–60 MHz)

Branchez le **Spyverter** sur l'entrée antenne de l'Airspy R2 (IN du Spyverter côté
Airspy, antenne HF sur l'entrée du Spyverter). Dans PyPhantom :

1. Cochez **Spyverter (+120 MHz)** : la fréquence affichée reste la vraie fréquence HF
   (ex. 7,1 MHz) tandis que le LO de l'Airspy est réglé à fréquence + 120 MHz.
2. Cochez **Bias-tee (Spyverter)** pour alimenter le Spyverter en 4,5 V via le bias-tee
   de l'Airspy R2 (sinon alimentation externe).
3. **Ech. (S/s)** : l'Airspy R2 ne supporte que **2 500 000** et **10 000 000** S/s —
   la liste est automatiquement réduite quand le récepteur est détecté.
4. **Mode gain** : *Linéarité* (LNA/MIX/VGA, recommandé) ou *Sensibilité*. Le curseur
   « Gain RF » répartit le gain sur les étages exposés par le pilote SoapySDR.

Le récepteur est piloté directement par `airspy.dll` (ctypes, racine du dépôt) : `radiolab/sources/airspy.py`.

## Test sans récepteur (fichier IQ)

```bat
python tools/make_demo_iq.py demo.cf32 10 1000000
python -m pyphantom --iq demo.cf32 --rate 1000000
```

Le fichier `demo.cf32` contient des stations synthétiques : AM à −150 kHz, FM à
+200 kHz, USB à +60 kHz par rapport à la fréquence centrale (100 MHz par défaut).

Le port RadioLab lit aussi les fichiers **WAV I/Q stéréo** produits par SDR# :
menu « Ouvrir un fichier I/Q… », ou en ligne de commande :
```bat
python -m radiolab.cli enregistrement_IQ.wav --freq 7100000 --mode USB --nr -o audio.wav
python -m radiolab.cli SDRSharp_20260101_120000Z_7100000Hz.cf32 --rate 2500000 --freq 7100000 --mode LSB -o audio.wav
```
Les fichiers **`.cf32` de SDR#** sont lus directement (I/Q complexe 32 bits brut) : le débit
se donne avec `--rate` (un .cf32 n'a pas d'en-tête) ou est demandé à l'ouverture dans l'interface.

## Utilisation

- **Barre de réception** : « Réglages » affiche ou masque le panneau latéral, « Aide » rappelle les raccourcis clavier (F1), et la barre d'état indique en permanence la source et le mode actifs.
- **Si le programme rame** : l'affichage passe de lui-même à 10, 5... images par seconde quand le tracé de la fenêtre prend plus
  de la moitié du temps, pour que la réception garde sa place (la barre d'état le dit ; case à décocher dans « Affichage »).
  « Diagnostic de lenteur (20 s) », au même endroit, écrit sur le Bureau un fichier qui dit où passe le temps : réglages,
  durées et noms de fonctions seulement.
- **Taille des fenêtres** : les barres de séparation se déplacent à la souris, entre les réglages, le centre et les curseurs
  (largeur), et entre le décodeur et le spectre (hauteur). La hauteur est retenue pour chaque décodeur.
- **▶ Airspy** : démarre le récepteur (ctypes sur `airspy.dll`). **Ouvrir un fichier I/Q…** : rejoue un
  enregistrement WAV I/Q ou **.cf32 de SDR#** (le débit est demandé à l'ouverture d'un .cf32).
- **Maj + clic sur le spectre/cascade** : pose un notch sur la raie visée, ou le retire (bande rouge). Il reste attaché à sa
  fréquence et il est mémorisé.
- **Clic sur le spectre/cascade** : accorde. **Molette** : pas ; **Ctrl+molette** : zoom. Le plan de
  bandes colore le spectre (amateur/radio/aéro/divers).
- **Modes** : AM, NFM, WFM, USB, LSB, CW, DSB, RAW, TETRA ; AM synchrone + anti-fading, binaural, note CW.
- **Gain** (0–21, réparti LNA/MIX/VGA), AGC, volume, muet, squelch, S-mètre (calibration dBm), décimation.
- **Enregistrement** : « ● Audio » (WAV) et « ● I/Q » au format choisi à côté — **WAV 16 bits** ou
  **CF32** (format brut de SDR#, sans limite de 4 Go, rejouable dans SDR# ou PyPhantom). Programmable
  via « Programmer… » (section Outils).
- **Scanner** (section Mémoires) : parcourt les mémoires ou une plage, s'arrête sur squelch, journal CSV.
- **Commande à distance** (section Outils) : **Commande réseau** = rigctl texte sur 127.0.0.1:4532
  (Gpredict, WSJT-X « NET rigctl ») ; **CAT série** = mêmes commandes sur un port COM (Gpredict en
  série, OmniRig) : régler le port COM et le baud.
- **Anti-bruit** : NB (claquements), NB secteur (bouffées à 100 Hz), NR spectrale (MMSE-LSA/Wiener), ANF (notch auto des
  porteuses), AM « côté le plus propre », AGC à trois vitesses — voir « Filtres anti-parasites » plus bas.
- **Mémoires** : import/export CSV (nom ; fréquence Hz ; mode ; groupe).

### Zoom : spectre et cascade

- **En direct.** Dès que la bande regardée est étroite, le spectre n'est plus tiré d'une FFT de toute
  la bande : le logiciel ramène la bande regardée à 0 Hz, réduit le débit et analyse ce signal réduit
  (`dsp/spectrum.py`, « loupe »). La finesse ne dépend plus que de la durée observée : jusqu'à 1,7 Hz.
  Case **Cascade nette au zoom** : raies fines et bon suivi du temps à la fois.
- **Résolution au choix, comme dans SDR#.** Section Affichage, liste **Résolution (FFT)** :
  « Automatique (suit le zoom) » ou un nombre de points imposé, de 4 096 à 1 048 576. La liste
  indique la finesse obtenue au débit actuel (« 262 144 points (9,5 Hz) » à 2,5 MS/s) et le choix
  est retenu d'une fois sur l'autre. Plus de points : raies plus fines, image plus lente à réagir.
- **Le passé.** Chaque ligne de la cascade garde aussi le spectre fin de **toute** la bande reçue
  (grande FFT de 262 144 points à 2,5 MS/s : 9,5 Hz par point). Après un zoom ou un déplacement, les
  lignes déjà tracées sont retracées à la nouvelle échelle en une fraction de seconde, y compris là
  où l'on ne regardait pas (`dsp/cascade.py`). Auparavant elles étaient étirées : après un zoom de
  2,5 MHz vers 20 kHz, tout le passé tenait en 12 pavés, et ce qui était hors de la vue restait noir.
- **Coût.** 84 Mo de mémoire à 2,5 MS/s pour 300 lignes, et environ 10 ms de calcul par ligne dans un
  fil d'exécution à part (l'affichage n'attend pas). Case **Cascade : passé net après un zoom**
  (section Affichage) pour s'en passer sur un ordinateur lent.
- **Limites.** Une ligne couvre environ 0,1 s : le passé ne peut pas être plus fin qu'une dizaine de
  hertz (38 Hz à 10 MS/s), alors que l'analyse en direct descend à 1,7 Hz. Au zoom très serré, ce qui
  a été tracé en direct est donc conservé quand on déplace la vue ; seul le reste vient de la
  mémoire. Les lignes retracées ont un grain un peu plus marqué que les lignes en direct. Un
  changement de débit (décimation) vide la mémoire.

### Raccourcis clavier (aussi affichés avec **F1**)

| Touche | Action |
|---|---|
| → / ← | fréquence : un pas vers le haut / le bas |
| Ctrl + → / Ctrl + ← | fréquence : dix pas |
| Page haut / Page bas | mode suivant / précédent |
| Espace | couper / rétablir le son |
| M | mémoriser la fréquence |
| R | enregistrer le son (marche / arrêt) |
| L | verrouiller la fréquence |
| P | fichier I/Q : pause / lecture |
| F1 | afficher cette liste |

### Dépannage

- **L'Airspy n'apparaît pas / « aucun périphérique »** : installez le pilote **WinUSB** avec
  [Zadig](https://zadig.akeo.ie/) (sélectionnez l'Airspy, WinUSB, Replace Driver), fermez
  SDR# ou tout autre logiciel qui l'occupe, puis relancez. Les DLL `airspy.dll`,
  `libusb-1.0.dll`, `pthreadVC2.dll` doivent être à côté du programme (elles sont à la racine
  du dépôt et embarquées dans l'exe fabriqué).
- **Le Spyverter n'est pas vu en HF** : cochez *Spyverter (+120 MHz)* et *Bias-tee* ; la
  fréquence affichée = fréquence réelle + 120 MHz.
- **Un autre logiciel (SDR#, RadioLab) ne marche plus** : le pilote WinUSB est pris par
  PyPhantom — quittez PyPhantom, ou réinstallez le pilote d'origine avec Zadig.
- **Audio haché** : montez la latence (Outils).
- **.cf32 illisible** : indiquez le débit à l'ouverture (`--rate` ou boîte de dialogue).
- **Fabriquer un .exe** : `fabriquer_exe.bat` (voir PyPhantom.spec) produit `dist\PyPhantom\`. Il compile les modules C++ de
  `cpp_dsp`, les charge un par un, fabrique l'exe, puis lui demande ce qu'il contient : le rapport s'affiche à la fin et reste
  dans `dist\verification.txt`. Le dossier source `cpp_dsp` n'est pas dans l'exe : ce sont ses modules compilés (`.pyd`,
  dans `_internal`) qui servent.
- **Vérifier un .exe déjà fabriqué** : `PyPhantom.exe --verifier rapport.txt`. Un module C++ absent est remplacé par sa version
  Python, plus lente, sans message pendant l'utilisation : ce rapport est le moyen de le savoir.
- **Au lancement de `PyPhantom.exe`, erreur \u00ab Point d'entr\u00e9e introuvable : libusb_set_option
  dans `C:\Program Files\PothosSDR\bin\uhd.dll` \u00bb** : PothosSDR est install\u00e9 et son dossier `bin`
  est dans le PATH ; en important SoapySDR au d\u00e9marrage, l'ancien PyPhantom chargeait `uhd.dll`,
  qui entre en conflit avec `libusb-1.0.dll`. **PyPhantom n'a plus besoin de PothosSDR pour
  l'Airspy R2** : depuis cette version, SoapySDR n'est charg\u00e9 que si vous cliquez sur
  *Lister* (les r\u00e9cepteurs SoapySDR), et les DLL `libusb-1.0.dll` / `pthreadVC2.dll` de
  l'application sont charg\u00e9es en premier, par chemin absolu. Si l'erreur persiste avec un
  ancien exe, retirez `C:\Program Files\PothosSDR\bin` du PATH syst\u00e8me du PC cible et
  recopiez tout le dossier `dist\PyPhantom\` (l'exe + `_internal` + les DLL Airspy).

## Ma position

Section *Ma position* du panneau de gauche : coordonnées (`43.12, 5.93`) ou locator (`JN33ad`). Elle sert aux distances
FT8 / FT4 et, pour MeshCore, aux distances, à la fin des trajets et au choix des relais proches. Un changement vaut dès le
message suivant. Vide ou mal écrite, aucune distance n'est affichée. Elle reste sur l'ordinateur.

## Décodage FT8 / FT4 (intégré)

Le panneau **« FT8 / FT4 (décodeur intégré) »** (à droite) décode les messages FT8/FT4
directement depuis l'audio démodulé :

1. Accordez une fréquence FT8 en **USB** (ex. **7,074 MHz** avec le Spyverter : cochez
   *Spyverter (+120 MHz)* + *Bias-tee*), bande passante ~3 kHz.
2. Dans le panneau FT8 : cochez **Activer**, laissez **Offset (Hz) = 1500** (position du
   signal FT8 dans la bande audio ; ajustez entre 200 et 3000 Hz si besoin).
3. Les messages décodés (indicatif, grid, report SNR) s'affichent en haut de la liste
   avec l'heure, ex. `14:32:05  CQ F1ABC JN18  -12dB`.

Le décodeur (package `pyphantom/ft8/`) suit la norme WSJT-X : 79 symboles de 0,16 s,
8 tons espacés de 6,25 Hz, synchro Costas, décodage LDPC(174,91) par propagation de
croyance, CRC-14 puis dépaquetage du message de 77 bits.

**Messages lus.** Outre les messages ordinaires, le texte libre, les indicatifs spéciaux et
DXpedition : les messages de concours — Field Day (`K1ABC W9XYZ 6A WI`), RTTY Roundup
(`K1ABC W9XYZ 579 WI`, `TU; …`), concours VHF européen (`<PA3XYZ> <G4ABC/P> R 590003 IO91NP`) —
et les balises WSPR de type 1. Le dépaquetage est comparé à 50 messages produits par l'outil
`ft8code` de WSJT-X (`tests_radiolab/test_ft8_messages.py`).

**Appels généraux faibles.** Quand la correction d'erreurs ne parvient pas à lire un signal, le
décodeur retente en supposant que le message est un appel général `CQ indicatif carré` (32 bits
connus d'avance sur 77 : c'est le « décodage a priori » de WSJT-X, limité à l'hypothèse utile en
écoute). Le message n'est gardé que si le CRC est juste, s'il se lit bien `CQ indicatif carré`
et s'il change au plus 36 bits reçus sur 174. Mesuré : sur une réception réelle de 18,100 MHz
(21 décembre 2026, 2 min 40 s), 20 messages au lieu de 18, dont le seul que WSJT-X lisait et pas
RadioLab ; rien d'inventé sur 30 minutes de bruit.

## WSPR : les balises de quelques milliwatts

Des milliers de radioamateurs émettent toutes les quelques minutes leur indicatif, leur locator et leur puissance :
la liste reçue montre où la propagation porte.

1. Mode **USB**, filtre par défaut, sur l'une de ces fréquences : 3,5686 ; 5,2872 ; 7,0386 ; 10,1387 ; **14,0956** ;
   18,1046 ; 21,0946 ; 24,9246 ; 28,1246 MHz. Les balises sont alors entre 1400 et 1600 Hz dans le son.
2. Panneau « Décodeurs » → **WSPR**. L'horloge de l'ordinateur doit être juste à deux ou trois secondes près.
3. Les émissions durent 1 min 51 s et commencent aux minutes paires ; les lignes arrivent juste après la minute paire
   suivante : `14:32  -21 dB  1487.3 Hz  F4ABC  JN18 23 dBm` (heure UTC, niveau, fréquence audio, message).
   Si « Ma position » est renseignée, la distance s'ajoute (`[JN18 640 km]`) ; un clic sur la ligne ouvre la carte du locator.
   Chaque balise est aussi ajoutée au fichier `WSPR_AAAAMMJJ.log` du Bureau (jour et heure UTC, fréquence de la période).

Le décodeur (`radiolab/dsp/wspr.py`) suit le protocole de K1JT : le message d'exemple du guide officiel est codé à
l'identique (paquet de 50 bits, début des symboles, polynômes, entrelacement). Sont lus aussi les indicatifs composés
(`EA8/F4ABC`) et les locators à 6 signes ; `<...>` remplace un indicatif qui n'a pas encore été entendu en clair.

| Mesure (signaux de synthèse) | |
|---|---|
| Une balise sur deux lue à | -31 dB dans 2500 Hz (le chiffre annoncé par WSJT-X) |
| Avec un évanouissement lent (0,1 Hz) | 19 sur 24 à -29 dB |
| 16 balises à 11,5 Hz l'une de l'autre, à -26 dB | 16 lues |
| 25 heures de bruit, de porteuses et de signaux abîmés | aucun faux message |
| Calcul | 2 à 6 s toutes les 2 minutes, dans un fil à part |

**Première réception réelle** (KiwiSDR de F6ABJ, 7,0386 MHz, 30 décembre 2026, périodes de 15:40 et 15:42 UTC) : 36 lignes
lues, dont les 10 que le KiwiSDR affichait au moment de la capture. Mêmes fréquences à 1 Hz près, niveaux 1 à 2 dB plus bas.
Rien n'est lu quand on inverse le même enregistrement en fréquence ou en temps.

WSPR n'a pas de contrôle d'erreur : une ligne n'est affichée que si le signal ressemble assez au message relu.

**Avant décembre 2026, ce décodeur ne pouvait lire aucune vraie balise** : son code, sa synchronisation et ses
indicatifs étaient inventés, et ses essais passaient parce que son émetteur d'essai avait les mêmes erreurs. La version
C++, copie du même protocole, a été retirée.

## HFDL : les avions en ondes courtes

Au-dessus des océans, les avions échangent avec une quinzaine de stations au sol : connexions,
positions, messages ACARS. Chaque station annonce toutes les 32 secondes les fréquences qu'elle
écoute, ce qui donne un signal régulier pour essayer.

1. Mode **USB**, filtre par défaut (100 à 2800 Hz).
2. Fréquence affichée = celle des listes, par exemple pour l'Europe de l'Ouest :
   **Shannon** 11384, 10081, 8942, 8843, 6532, 5547, 3455, 2998 kHz ; **Reykjavik** 17985, 15025,
   11184, 8977, 6712, 5720, 3900 kHz ; **Canaries** 21955, 17928, 13303, 11348, 8948, 6529 kHz.
   De jour, essayez plutôt 8 à 13 MHz ; de nuit, 3 à 6,5 MHz.
3. Panneau « Décodeurs » → **HFDL**. Le signal ressemble à de courtes salves de souffle de 2 secondes.
   Un calage à ±100 Hz suffit : le décodeur mesure et corrige le décalage.

Chaque ligne affichée a passé son contrôle (CRC-16) : `HFDL  avion 3944E8 → Shannon (Irlande)
compte rendu de performances  vol AFR066  48.8566°N 12.3456°O  13:37:42 UTC  [600 bit/s, +14 dB]`.

Le décodeur (`radiolab/dsp/hfdl.py`) traite les quatre débits (300 à 1800 bit/s), les salves
simples et doubles, et corrige les échos des ondes courtes. Son générateur de signaux d'essai a
été contrôlé avec le décodeur libre `dumphfdl`, qui lit sans erreur les salves qu'il fabrique.
La table des stations est la version 52 ; les fréquences changent parfois.

**Carte.** La position annoncée par un avion (compte rendu de performances) est placée sur la
carte commune (bouton du panneau ADS-B), ainsi que la station au sol quand c'est elle qu'on entend.

## Capteurs météo sans fil (433,92 MHz)

Thermomètres, hygromètres, pluviomètres et anémomètres du commerce envoient leurs mesures en clair, toutes les 30 à
60 secondes. S'accorder vers **433,900 MHz** (décalé de 433,920 pour ne pas tomber sur le point central de l'Airspy) et
choisir « Capteurs météo sans fil » dans les décodeurs numériques. Le mode et la fréquence affichée n'ont pas
d'importance : toute la bande, de 433,72 à 434,12 MHz, est écoutée d'un coup. Un simple brin de 16,5 cm suffit comme
antenne.

Un **tableau** donne une ligne par capteur, mise à jour sur place :

| Modèle | N° | Canal | Température | Tendance | Mini / maxi | Humidité | Point de rosée | Pluie, vent, divers | Pile | Niveau | Émet toutes les | Vu il y a |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Oregon THGR122N | 231 | 3 | 18,7 °C | ↗ +0,8 °C/h | 17,9 / 18,7 | 45 % | 6,5 °C | | bonne | 24 dB | 41 s | 12 s |
| Station WH1080 | 136 | | 22,9 °C | → stable | 22,7 / 23,1 | 41 % | 8,9 °C | pluie 12,6 mm (+0,3), vent 12 km/h, de NO (315°) | bonne | 31 dB | 48 s | 3 s |

- Clic sur un titre de colonne : tri. Ton propre capteur est sans doute parmi les plus forts (colonne « Niveau »).
- Point de rosée, tendance, mini et maxi, pluie tombée et intervalle sont **calculés** depuis le début de l'écoute ; les
  capteurs n'envoient que la mesure du moment. La tendance demande un quart d'heure.
- « À confirmer », dans la ligne d'état : modèles sans vraie somme de contrôle, montrés à leur deuxième émission (une
  minute environ), si les deux mesures se suivent.
- « 165 (2) » : deux capteurs du même modèle portent le même numéro. Ils ont chacun leur ligne.
- Changer de fréquence ne vide pas le tableau ; le bouton « Effacer le tableau » le fait.
- « Émission(s) laissée(s) de côté » : les lectures ne prennent jamais plus de 30 % d'un cœur. Au-delà, elles attendent la
  prochaine émission du capteur, pour ne pas ralentir le reste du programme.

**Journal** (case « Journal », cochée au départ) : un fichier `Capteurs433_AAAAMMJJ.csv` par jour, sur le Bureau, avec une
ligne quand la mesure d'un capteur change et au moins une toutes les dix minutes. Il s'ouvre directement dans un tableur ;
tant qu'il y est ouvert, les nouvelles lignes attendent.

**Modèles lus** (vendus sous beaucoup de marques) :

| Famille | Mesures | Contrôle |
|---|---|---|
| Oregon Scientific 2.1 et 3 | température, humidité, pluie, vent, pression, UV | somme |
| Fine Offset WH2, WH5 ; stations WH1050, WH1080, WH3080 (Froggit, Misol, TFA...) | température, humidité, vent, pluie | CRC |
| Alecto (températures, pluie, vent) ; Alecto WS-1200 et WH0530 | température, humidité, pluie, vent | somme, CRC |
| Hideki, Cresta, TFA, Bresser 5CH | température, humidité, pluie, vent | XOR et CRC |
| LaCrosse TX, TX141, TX141TH, TX141W | température, humidité, vent | somme, CRC |
| TFA Twin Plus, 30.3211, Drop, thermomètre de piscine | température, humidité, pluie | somme |
| Lidl Auriol (HG02832, AHFL, AFT 77 A1 et B2), GT-WT-03 | température, humidité | somme, CRC |
| Bresser 3CH, Rubicson, inFactory, Kedsum, Esperanza, Conrad S3318P | température, humidité | somme, CRC |
| Nexus, Prologue, ThermoPro TX2, Auriol AFW 2 A1 et 4-LD6654, ancien Bresser 3CH | température, humidité, pluie | **aucun** : le même message 3 ou 4 fois de suite, puis une deuxième émission qui s'accorde avec la première |

Le numéro d'un capteur est tiré au hasard à chaque changement de pile ; le « compteur de pluie » est un cumul, seule sa
hausse compte.

**Seuls les capteurs météo sont lus.** Alarmes, télécommandes, clés de voiture, détecteurs d'ouverture et pression des
pneus partagent cette bande : ils ne sont ni reconnus, ni signalés. Les stations récentes en 868 MHz (Ecowitt, Bresser
5 en 1...) utilisent une autre modulation et ne sont pas lues.

Vérifié sur les enregistrements réels du projet rtl_433 (non copiés ici) : 542 émissions de capteurs lues sur 544, sans une
valeur fausse ; 878 enregistrements d'autres appareils n'ont rien affiché, sauf cinq où un vrai capteur météo passait en
même temps. Sur un vrai enregistrement de 77 secondes dans une bande très chargée, 58 capteurs différents ont été entendus.
Code : `radiolab/dsp/sensors433.py` (écoute), `radiolab/sensors_view.py` (tableau et journal).

## APRS : stations et météo des radioamateurs (144,800 et 433,775 MHz)

Contrairement aux capteurs du commerce, une station APRS donne son **indicatif et sa position**. S'accorder sur
**144,800 MHz** en NFM et choisir « APRS / packet VHF 1200 bauds ». Une station n'émet que toutes les 10 à 30 minutes : laisser
tourner.

**LoRa APRS** : le bouton de mode **LORA APRS** règle lui-même la fréquence (433,775 MHz) et le décodeur (SF12, 125 kHz). Ce sont
d'autres stations, souvent plus nombreuses que sur 144,800 MHz, et elles se lisent bien en dessous du bruit (essais : jusqu'à
-22 dB). Une trame dure de 2 à 6 secondes et dessine sur la cascade un rectangle de 125 kHz de large. Il faut recevoir au moins
312 kHz de bande. Le tableau et la carte sont les mêmes ; la colonne « Niveau » donne le rapport signal / bruit.

Un tableau donne une ligne par station : type, distance et azimut depuis « Ma position », température, humidité, point de
rosée, pression, vent, pluie, télémétrie ou texte, et le relais qui nous l'a transmise. Double-clic : la carte. Sous chaque
trame météo ou de télémétrie, la fenêtre de texte ajoute sa traduction :

    F4WX-13>APRS,F1ZZZ-3*:!4331.20N/00556.40E_220/004g005t045r000p000P000h65b10132
        météo : 7,2 °C, 65 % d'humidité, 1013,2 hPa, vent sud-ouest 6 km/h, rafales 8, pluie 0 mm

- **Lus** : positions en clair, compressées et Mic-E (portatifs Kenwood, Yaesu...), objets, météo avec ou sans position,
  télémétrie, notices de télémétrie, états.
- **Télémétrie** : les voies d'un relais (`T#004,128,000,...`) sont de simples nombres tant que la station n'a pas envoyé sa
  notice (noms, unités, calculs). Elle est gardée dès qu'elle passe.
- L'étoile suit le relais que l'on entend vraiment.
- Une valeur impossible (capteur en panne) n'est pas affichée. La liste n'est pas enregistrée.

Formats vérifiés sur les exemples de la spécification APRS 1.0.1 ; le LoRa APRS l'a été à l'antenne (stations, relais et météo,
jusqu'à 9 dB sous le bruit). Code : `radiolab/dsp/aprs.py`, `radiolab/aprs_view.py`, `radiolab/dsp/lora.py`.

## Radiosondes : les ballons météo (400 à 406 MHz)

Les services météo lâchent des ballons une ou deux fois par jour. Leur sonde envoie en clair, chaque seconde, sa position GPS
et ses mesures, jusque vers 30 km d'altitude. En métropole, les stations connues sont Trappes, Brest, Bordeaux, Nîmes et
Ajaccio (liste publiée sur data.gouv.fr en 2013, à vérifier), pour des mesures à 0 h et 12 h UTC : le départ a lieu un peu avant.

S'accorder vers **403 MHz** et choisir « Radiosondes » dans les décodeurs numériques. Il n'y a rien d'autre à régler : le
programme cherche lui-même les sondes dans toute la bande reçue, quels que soient le mode et la fréquence affichée, et en suit
jusqu'à cinq à la fois. Avec l'Airspy à 2,5 MS/s, trois positions couvrent toute la bande : 401,3, 403,5 et 405 MHz.

    21:07:16  RS41 n° K1930308 : 45,6683° 15,8595° ; altitude 29 305 m, monte à 7,2 m/s, dérive de 55 km/h vers 277°, ...

Une ligne par sonde toutes les dix secondes, avec distance, azimut et hauteur depuis « Ma position ». Les sondes sont aussi
placées sur la carte commune. « DESCEND » veut dire que le ballon a éclaté.

| Modèle | Position | Mesures | Vérifié sur de vrais signaux |
|---|---|---|---|
| Vaisala RS41 | oui | température, humidité, pression (SGP) | oui : trois sondes, dont deux en vol |
| Meteomodem M20 | oui | température, humidité, pression | oui |
| Meteomodem M10 | oui | température, humidité | trames, numéro et mesures oui ; **position non** (la sonde enregistrée n'avait pas encore son GPS) |
| Graw DFM-06, 09, 17 | oui | température (si la sonde envoie ses canaux) | oui, une au sol et une en vol ; température non |

Rien n'est affiché sans contrôle juste : correction Reed-Solomon et CRC pour la RS41, somme de contrôle pour les M10 et M20.
Les DFM n'ont pas de somme de contrôle : il faut deux positions de suite cohérentes. Les RS41 militaires chiffrent leurs
mesures : elles sont signalées, et rien n'est lu. Les autres modèles (iMet, LMS6...) ne sont pas lus.

Code : `radiolab/dsp/radiosonde.py` (réception), `radiolab/dsp/sonde_frames.py` (trames).

## VDL2 : la liaison de données des avions (136,600 à 136,975 MHz)

Successeur de l'ACARS, bien plus rapide. S'accorder vers **136,690 MHz** (entre deux canaux, pour que le point central de
l'Airspy ne gêne pas), puis cliquer sur le bouton de mode **VDL2**, ou choisir « VDL2 » dans les décodeurs numériques. Les
seize canaux sont lus à la fois. Il faut une antenne qui reçoive bien autour de 137 MHz, avec vue sur le ciel.

    18:43:12  Avion HB-IJW (0468D2), vol LX72K  [136,975 MHz]
    18:43:15  Station au sol 2D4917 (LSZH) : 47,5° 8,6°

**Ce qui est affiché, et rien d'autre :**

- l'identité des avions : adresse, immatriculation, numéro de vol ;
- leur position, quand ils la donnent en se signalant aux stations. Elle est arrondie au dixième de degré (environ 10 km) et
  assez rare : pour suivre les avions, l'ADS-B reste bien meilleur ;
- les stations au sol, avec leur aéroport et leur position ;
- les METAR, SIGMET et AIRMET, rangés dans les mêmes listes que ceux de l'ACARS.

Le texte des autres messages est destiné à quelqu'un d'autre : il n'est ni affiché, ni gardé (un test le vérifie).

Vérifié sur deux vrais enregistrements publics (région de Zurich, Australie) : 48 trames justes sur le premier et 18 sur
le second. Rien ne s'affiche sans contrôle juste (Reed-Solomon, puis contrôle sur 16 bits). La position des avions suit la
même écriture que celle des stations, vérifiée, mais aucun avion ne l'avait donnée dans ces enregistrements.

Code : `radiolab/dsp/vdl2.py`.

## Compteurs : lire son propre compteur d'eau (wireless M-Bus, 868,95 MHz)

Un compteur « radio » (eau, chaleur, gaz) envoie tout seul son index, toutes les 8 à 30 secondes,
en salves de quelques millisecondes sur 868,95 MHz (norme EN 13757-4, modes T1 et C1). La section
**Compteurs** sert à contrôler l'index de **son propre** compteur, pour information (aucune
valeur de preuve). Trois règles sont tenues par le programme lui-même :

- **un seul compteur** : on indique le sien ; toute trame d'un autre émetteur est abandonnée dès
  ses 10 premiers octets (l'adresse, toujours en clair). Elle n'est ni lue en entier, ni affichée,
  ni gardée ; seul un nombre « ignorées » avance ;
- **écoute seule** : aucune émission, rien à ouvrir ni à brancher sur le compteur ;
- **pas de contournement** : une trame chiffrée (AES) est signalée, et on s'arrête là — sauf si tu
  fournis **ta propre clé**, celle que le gestionnaire t'a donnée pour ton compteur : le champ
  **« Clé AES (gestionnaire) »** du panneau (32 hexadécimaux, saisie masquée, jamais enregistrée)
  n'est alors transmise qu'à `wmbusmeters` via `--key=` pour lire tes trames. Sans clé valide,
  aucune trame chiffrée n'est jamais passée à un autre logiciel ; la commande copiable reste en `NOKEY`.

wmbusmeters (externe, GPL v3 — voir `tools/wmbusmeters/README.md`) complète le décodeur
interne pour les formats propriétaires (Diehl/IZAR…) et, avec ta clé, les trames chiffrées
de ton compteur. **Détection automatique** : `wmbusmeters(.exe)` cherché dans le PATH, le
dossier de l'exe, `_internal`, la racine du dépôt et `tools/wmbusmeters/` — ou installation
via `tools\wmbusmeters\fetch_wmbusmeters.bat` (Windows) / `apt install wmbusmeters` (Linux).
Le champ « wmbusmeters » du panneau sert à forcer une commande (ex. `wsl wmbusmeters`).

Mode d'emploi :

1. Antenne branchée **directement sur l'Airspy** (pas à travers le SpyVerter), case SpyVerter
   décochée, bias-tee coupé, **2,5 MS/s sans décimation**. À 868 MHz un simple brin de 8,5 cm fait
   une antenne quart d'onde ; posez-la près du compteur.
2. Section « Compteurs » : écrire l'identité de son compteur. Pour un compteur Diehl / Sappel à
   module IZAR, c'est l'inscription du cadran : une lettre, l'année, deux lettres, puis le numéro à
   6 chiffres (exemple inventé : `K24MB 004711`). Ces compteurs émettent cette inscription dans
   leur adresse, on la reconnaît donc sans tâtonner. Sinon, donner les 8 caractères de
   l'identifiant radio imprimé sur le module.
3. « Accorder sur 868,95 MHz », puis cocher « Lire mon compteur ». Le tableau au-dessus du spectre
   reçoit une ligne par trame de son compteur : heure, mode (T1, C1 A ou B), niveau, rapport
   signal/bruit, compteur, index, état. Un clic sur une ligne montre la trame en hexadécimal.

**Numéro radio inconnu ?** Si le tableau reste vide alors que le nombre « ignorées » monte, le
module émet un autre numéro que l'inscription du cadran. Posez l'antenne **contre** le compteur,
baissez le gain, cliquez « Trouver mon compteur (signal le plus fort) » et patientez une minute et
demie. RadioLab ne lit alors que l'en-tête des salves, ne retient qu'un émetteur à la fois — le plus
fort — et ne l'annonce que s'il se détache : entendu 3 fois, 10 dB au-dessus de tout autre (ou
30 dB de signal/bruit s'il est le seul entendu). Les autres émetteurs ne sont ni affichés ni
gardés. Le résultat est une **proposition** : si votre compteur est resté muet pendant l'écoute,
le plus fort est celui d'un voisin. Comparez-la donc au numéro imprimé sur le module avant de
cliquer « Utiliser cette identité » ; puis, la lecture lancée, éloignez l'antenne d'un mètre : le
niveau de votre compteur doit chuter nettement, pas celui d'un voisin. Sur un enregistrement de 2 à
3 minutes : `python -m radiolab.wmbus chercher capture.wav`.

Selon le compteur, la colonne « État » dit :

| État | Ce que fait RadioLab |
|---|---|
| en clair | lit l'index et la date (enregistrements de la norme EN 13757-3) |
| format Diehl | ne l'interprète pas ; donne la trame contrôlée et la commande `wmbusmeters` toute prête |
| chiffrée : arrêt | rien de plus : la clé appartient au gestionnaire du compteur |
| abîmée | un contrôle (CRC) est faux : rapprocher l'antenne |

Les modules IZAR R3/R4 utilisent un format propre à Diehl, que le logiciel libre
[wmbusmeters](https://github.com/wmbusmeters/wmbusmeters) sait lire. Collez-lui la commande
copiée, par exemple `wmbusmeters --format=json 1944…  MonCompteur auto 416e4867 NOKEY`, et lisez
`total_m3`. Si wmbusmeters est installé (sous Windows : dans WSL), écrivez `wsl wmbusmeters` dans
le champ « wmbusmeters » : RadioLab lui passe alors lui-même les trames de son compteur — jamais
une trame chiffrée — et remplit la colonne « Index ».

Sans interface, sur un enregistrement I/Q (5 minutes au plus en WAV à 2,5 MS/s : le format
s'arrête à 4 Go, soit 6 min 40 s ; au-delà, enregistrer en `.cf32` et ajouter `--debit 2500000`) :

```bat
python -m radiolab.wmbus identifiant "K24MB 004711"
python -m radiolab.wmbus lire RadioLab_..._868950000Hz_IQ.wav --compteur "K24MB 004711"
python -m radiolab.wmbus convertir RadioLab_..._868950000Hz_IQ.wav capture.cu8
```

La troisième commande produit le format de `rtl_sdr` (1,6 MS/s, 8 bits) pour la chaîne
[rtl_wmbus](https://github.com/xaelsouth/rtl-wmbus) puis wmbusmeters (sous Linux ou WSL) :
`cat capture.cu8 | rtl_wmbus | wmbusmeters --format=json stdin:rtlwmbus MonCompteur auto 416e4867 NOKEY`.
Attention : un enregistrement brut contient tout ce qui a été capté, voisins compris. Donnez
toujours l'identifiant de son compteur à wmbusmeters, et effacez l'enregistrement après usage.

Pour essayer sans récepteur : `python tools/make_wmbus_demo.py demo_868950000Hz_IQ.wav` fabrique
une capture avec quatre compteurs **fictifs** (`K24MB 004711`, un voisin, `12345678` en clair avec
un index de 64,123 m³, `87654321` chiffré).

Le démodulateur (`radiolab/dsp/wmbus.py`) tolère ±50 kHz de décalage et un rythme de 90 à 110 kHz
en T1. Son générateur de signaux a été contrôlé avec `rtl_wmbus`, qui relit à l'identique les
salves T1, C1 format A et C1 format B qu'il fabrique ; sur les enregistrements d'exemple publiés
avec `rtl_wmbus`, RadioLab retrouve toutes les trames que celui-ci décode. Non traité : le mode
S1 (868,3 MHz). Écouter des émissions qui ne vous sont pas destinées peut être interdit : cette
section est faite pour son compteur, et lui seul.

## Interface façon OpenWebRX (option `--ui pyphantom`)

Par défaut, PyPhantom lance l'**interface de RadioLab 0.15** (`radiolab/gui.py`, celle du
dépôt RadioLab). L'interface « moderne » façon OpenWebRX reste disponible :
`python -m pyphantom --ui pyphantom` — thème sombre global (QSS dans
`pyphantom/gui/style.py`), **barre de contrôle en haut** avec titre + **fréquence en grand
afficheur LCD**, grande **waterfall + spectre au centre**, **panneaux latéraux à onglets**
à droite (Favoris, FT8/FT4, Décodeurs, TETRA, Numérique) et **S-mètre dans la barre de
statut en bas**.

## Fonctions inspirées d'OpenWebRX

- **Ruban de plan de bandes** : cochez **Bandplan** (ou touche **B**) pour colorer et nommer
  les bandes sur le spectre (plan de bandes Europe/R1 de `radiolab/bandplan.py`, comme le
  « band plan ribbon » d'OpenWebRX).
- **Thèmes de waterfall** : combo **Thème** (Default, Gris, Nuit, Vert, Ambre — comme les
  profils de couleur d'OpenWebRX), persisté dans la config.
- **Scan des favoris** : cochez **Scan favoris** dans le panneau « Favoris » (seuil en dB) :
  PyPhantom balaie les fréquences enregistrées, s'accorde sur chacune, et **s'arrête tant
  qu'un signal dépasse le seuil** (maintien 3 s après la fin du signal), via
  `radiolab/scanner.py`.
- **Raccourcis clavier** (F1 pour la liste) : ←/→ accorder, +/- zoom, M muet, B bandplan,
  Espace START/STOP, clic sur le spectre = accord à cette fréquence, molette = zoom.

## TETRA (panneau « TETRA », à droite)

Le décodeur TETRA vit dans le panneau dockable **« TETRA (pi/4-DQPSK, canal 25 kHz) »** à droite :
cochez **Activer**, réglez la fréquence sur un canal TETRA (25 kHz) puis START. Le flux I/Q est
décimé vers ~250 kS/s (`PolyDDC`) puis envoyé au décodeur (`pyphantom/decoders/tetra.py`,
miroir de `radiolab/dsp/tetra.py`) : repérage des salves, décodage BSCH (cellule MCC/MNC/couleur),
verrouillage porteuse, qualité %, erreur de fréquence, compteurs par timeslot (TS1–TS4, filtre
de timeslot sélectionnable), version « Standard » ou « Amélioré (expérimental) ». Le décodage
BSCH et l'identification MCC/MNC/couleur ont été validés sur des enregistrements réels. La case
**Voix ACELP** peut utiliser `sdecoder` ou le backend optionnel OpenACELP compilé avec
`OPENACELP_ENABLE=ON`. La chaîne logicielle relie les salves normales, l'AACH, le décodage TCH/S
avec BFI, OpenACELP/`sdecoder`, puis la sortie PCM 8 kHz ré-échantillonnée à 48 kHz. Un timeslot
est sélectionné à la fois (Auto ou TS1–TS4) pour ne pas mélanger les appels ; les communications
chiffrées TEA ne sont pas déchiffrées. Les vecteurs TCH/S et le routage audio sont testés, mais une
validation sur un enregistrement vocal réel reste nécessaire. Les salves de données TETRA ne sont
pas encore décodées nativement. Lancer l'analyse TETRA demande un débit d'au moins ~54 kHz autour
de la porteuse (tous les débits proposés, 250 kS/s et plus, conviennent).

Les autres décodeurs de `radiolab/dsp/` sont dans le panneau **« Décodeurs numériques »** :
RTTY (automatique, 45, 50, 75 bauds), PSK (automatique, 31, 63, 125), morse (CW), packet 300 (HF), APRS 1200 (VHF), AIS, ACARS, HFDL, NAVTEX,
FAX météo, SSTV, WSPR, JT65, Olivia, Contestia, Hellschreiber, DCF77, ALS162 — alimentés sur l'audio démodulé via
`radiolab.dsp.hfdigi.make_decoder`, avec choix du **centre audio (Hz)** (1500 Hz pour WSPR, Olivia, Contestia
et les modes JS8Call, 1000 Hz sinon) et du mode de réception conseillé (NFM pour APRS/AIS/SSTV, AM pour
ACARS, USB pour HFDL, CW pour le morse). FT8/FT4 restent dans leur panneau dédié avec réglage de
l'offset.
Les modes étiquetés **« ébauche »** (voir ci-dessous) y figurent pour mémoire : ils ne décodent rien.

## Décodeurs audio (panneau « Décodeurs »)

Le combo **Décodeurs** couvre les modes audio de `radiolab/dsp/hfdigi.py` : RTTY, PSK, CW,
packet, APRS, AIS, ACARS, HFDL, NAVTEX, FAX, SSTV, Hell, WSPR, FT8/FT4, JS8Call Normal/Fast/Turbo/Slow/Ultra, DCF77, Allouis. Le bouton
de mode **TETRA** envoie le flux I/Q au décodeur TETRA (`receiver.py`, `IQ_ANALYSIS_MODES`).
Pour RTTY, voir plus bas. Pour JS8Call, le panneau affiche le sous-mode, la
durée du symbole, le débit, le cycle, le type Costas, le centre audio et l’état actif/inactif.

### Saturation de l'Airspy

La ligne **Marge** (section *Source*, sous le gain) donne l'écart entre la crête du signal reçu et la pleine échelle du
convertisseur, sur les 3 dernières secondes. À zéro, l'Airspy écrête : un signal fort s'étale sur toute la bande
(grands traits horizontaux dans la cascade) et cache les autres ; l'avertissement reste affiché une minute. Remède :
baisser le gain. La mesure ne voit pas un préamplificateur extérieur qui saturerait avant l'Airspy.

## LoRa et MeshCore

Boutons de mode **LORA** (SF7, 125 kHz par défaut) et **LORA MeshCore** (869,618 MHz, SF8,
62,5 kHz : le réglage du réseau français). SF7 à SF12, en-tête explicite, codages 4/5 à 4/8.

- **Réseau** (section *MeshCore*) : liste des réglages radio publiés (France et Royaume-Uni en bande étroite,
  Europe longue portée, Portugal, États-Unis / Canada, Australie, Nouvelle-Zélande). En choisir un règle le
  décodeur et accorde le récepteur. Seul le réglage français a été vérifié sur l'air.
- **Messages** (onglet) : un message par ligne — heure, canal, auteur, texte, région — avec un filtre par
  canal et une couleur par canal. Les répétitions par les relais sont comptées dans la ligne du message
  (détail dans son infobulle) au lieu d'ajouter des lignes.
- **Noms des relais** : un paquet ne désigne ses relais que par le début de leur clé (`5066`). Dès qu'un répéteur
  s'est annoncé, son nom remplace le code dans les messages, le tableau et les courbes, y compris aux sessions
  suivantes. Le code reste si deux relais commencent pareil ; un « ? » suit le nom quand le paquet n'en donne qu'un
  octet (confusion possible). L'onglet *Paquets* et le journal gardent les codes.
- **Chercher les noms** (onglet *Nœuds*) : lit une fois, à la demande, la liste publique de la carte officielle
  [map.meshcore.io](https://map.meshcore.io) et garde les répéteurs, salons et capteurs à moins de 200 km de *Ma
  position* (`radiolab/meshdirectory.py`). Leurs noms remplacent les codes ; ceux par lesquels un paquet est passé depuis
  moins de 30 jours sont placés sur la carte, avec la mention « carte publique », y compris ceux qui s'annoncent sans
  donner leur position. Un relais que personne n'y a inscrit garde son code. La liste vaut pour l'endroit où elle a été
  lue : à plus de 50 km de là, elle est mise de côté (un même code y désigne d'autres relais) jusqu'à une nouvelle lecture
  ou jusqu'au retour. **Nommer le relais…** donne un nom à la main
  au relais cliqué, ou d'après un lien `meshcore://contact/…` (QR code de l'application). La colonne *Signature* dit d'où
  vient le nom ; une annonce reçue l'emporte sur l'annuaire, et un nom donné à la main sur tout.
- **Annonces falsifiées** : une annonce mal signée est écartée en entier, chemin compris, et comptée dans la ligne d'état du décodeur.
  Un nœud est reconnu à sa clé publique entière, pas à ses premiers octets.
- **Chemins non authentifiés** : chaque relais ajoute lui-même son code au chemin d'un paquet, et rien dans MeshCore ne le
  protège (ni la signature des annonces, ni le code de contrôle des messages, ni celui des régions). Un émetteur
  malveillant peut donc y inscrire un relais qui n'a rien relayé. La carte, les trajets et l'infobulle des messages le
  disent ; « annonce vérifiée », dans la colonne *Signature*, ne vaut que pour l'annonce du nœud.
- **Trajet d'un message** : double-clic sur un message (ou clic, carte ouverte). La carte trace chaque réception, de
  relais en relais jusqu'à *Ma position*.
  Un pointillé passe par-dessus un relais dont la position est inconnue. L'émetteur n'est pas placé : le message ne
  dit pas où il est.
- **Niveaux** (onglet) : niveau de chaque relais entendu directement, sur 24 h. *Poser un repère* au moment de changer
  d'antenne compare l'avant et l'après.
- **Recherche** (texte, auteur ; accents et majuscules indifférents), **export CSV** des messages affichés, et
  **alerte sur un mot** (mot entier, dans le texte des messages).
- **Données de groupe** (`GRP_DATA`) de vos canaux : type, application et contenu brut, dans l'onglet *Paquets*.
- **Paquets** (onglet) : tout le reste en texte — annonces, traces, accusés, messages des canaux sans clé.
- **Alerte sonore** : un bip et la ligne en rouge pour un nouveau message sur les canaux indiqués
  (`#emergency` par défaut). **Journal** (case à cocher, décochée par défaut) : chaque paquet reçu est
  ajouté au fichier `MeshCore_AAAAMMJJ.log` du Bureau ; les messages de vos canaux y sont en clair.
- **Frise des trames** : à la place du tracé de niveau, un trait par trame de la dernière minute, à la hauteur
  de son niveau (vert : lue, rouge : abîmée, orange : sans CRC, gris : en-tête illisible) ; la ligne d'état
  donne la part du temps où le canal est occupé.
- **Trames qui se chevauchent** : la recherche continue pendant la lecture d'une trame. Une trame lue sans faute est
  refabriquée et **soustraite du signal** ; ce qu'elle cachait est alors relu. Mesuré en superposant deux vraies trames
  MeshCore (captures publiques) à des instants et des niveaux variés (écart de 3 à 15 dB) : la plus faible est lue
  79 fois sur 84, contre 23 avant ; aucune fausse lecture. Il faut que la plus forte soit lue sans faute, et que les
  deux aient le même SF.
- **Annonces vérifiées** : la signature Ed25519 de chaque annonce est contrôlée avec la clé qu'elle annonce
  (`dsp/ed25519.py`, vérification seule). Une annonce à la signature fausse est signalée et n'entre ni dans
  la liste des nœuds ni sur la carte. (Une annonce authentique *réémise* telle quelle reste valide.) Les clés que
  personne ne possède, avec lesquelles on peut fabriquer des signatures, sont refusées : c'est plus strict que la
  RFC 8032 et que les bibliothèques courantes, sans effet sur un vrai nœud.
- **Traces, recherches de voisins, accusés** : une trace de route montre les relais demandés et le niveau
  noté par chacun ; les recherches de répéteurs voisins et leurs réponses sont lues ; un accusé de réception
  n'affiche que son code (il renvoie à un message privé, qui n'est pas lu).

- **Deux réglages à la fois** : MeshCore est écouté en SF8 (réseau français) et en SF7 (d'autres réseaux) ; une
  trame SF7 est signalée comme telle. Les deux partagent le filtre du canal.
- **Carte** (bouton à droite des onglets) : une fenêtre avec, sur fond OpenStreetMap, les nœuds qui annoncent leur
  position (répéteurs, appareils, salons, capteurs), leur nom, et au clic leur niveau, leur identifiant et l'âge
  de la dernière réception. Il faut Qt WebEngine (`pip install PySide6-Addons`, déjà compris dans `PySide6`) et
  Internet pour le fond ; sans Internet les nœuds sont placés sur un fond uni. Un relais lointain ne s'annonce
  qu'environ tous les deux jours (47 h d'usine) : les installations fixes sont donc gardées 30 jours, d'une
  session à l'autre (case à décocher dans la section *MeshCore*, ce qui efface aussi ce qui était enregistré).
  Les appareils portés par quelqu'un restent en mémoire 24 h et ne sont jamais enregistrés ; un nœud qui retire
  sa position quitte la carte à son annonce suivante.
- **Nœuds entendus** (onglet) : ceux qui s'annoncent et les relais qui répètent les paquets, avec leur niveau
  quand on les entend directement. Un relais n'a de nom qu'après son annonce. Les auteurs des messages n'y
  figurent pas, et la liste elle-même n'est pas enregistrée. Un clic sur un titre de colonne trie, un clic sur un nœud
  ouvre la carte centrée sur lui ; « Dernière fois » s'écrit « il y a 5 min ».
- **Région** : un paquet ne porte qu'un code calculé à partir du nom de la région ; RadioLab le compare aux noms
  qu'il connaît (guide Var / Toulon, régions françaises, et ceux ajoutés dans les réglages).
- **Affiché** : type de paquet, route, chemin (relais traversés), niveau, nombre de réceptions du même
  paquet (chaque relais le répète). Les **annonces** des nœuds, émises en clair, donnent leur nom, leur
  type et leur position éventuelle, placée sur la carte (voir plus haut).
- **Messages de groupe** (section *MeshCore (mes canaux)*) : lus en clair pour les canaux dont on possède la
  clé. Le canal **Public** l'est d'office : sa clé est publiée par MeshCore et présente dans tous les
  appareils. On peut ajouter des canaux `#nom` (la clé vient du nom ; un bouton ajoute ceux du guide Var /
  Toulon) et des canaux privés (`nom=clé` ou lien `meshcore://` ; la clé n'est jamais enregistrée). Aucune clé n'est cherchée ni devinée.
- **Non lus** : les canaux non indiqués et les messages directs d'une personne à une autre.
- **Méthode** (`dsp/lora.py`) : chaque symbole est multiplié par la rampe inverse, une FFT donne sa valeur.
  L'écoute permanente ne coûte que deux FFT par symbole, et chaque échantillon n'est regardé qu'une fois.

| Mesure | Ancienne version (sans le module C++) | Actuelle |
|---|---|---|
| Vraies trames lues (11 captures publiques, 13 trames) | 0 | 12 |
| Charge sur du bruit, tampon plein | 83 % d'un cœur | 2 % |
| Charge avec une porteuse parasite | 123 % | 2 % |
| Charge sur une réception réelle à 869,618 MHz (Airspy R2) | 57 % | 1,4 % |

Sensibilité en SF8 / 62,5 kHz (synthèse) : 18 trames sur 20 lues à -10 dB, 12 sur 20 à -12 dB. Dix minutes de bruit :
aucun message. L'écart de fréquence accepté va jusqu'à ±15 kHz en 62,5 kHz de bande.

**Fréquence qui glisse pendant la trame** (quartz qui chauffe) : le temps et la fréquence sont suivis
séparément, groupe de symboles par groupe de symboles, et une trame au CRC faux est relue une fois avec un
suivi plus nerveux. En synthèse (SF8 / 62,5 kHz, 1 point = 244 Hz) : une trame de 140 octets est lue avec un
glissement de 8 points, une trame de 40 octets avec 2 points ; au-delà, elle est perdue. La trame réelle non
lue des captures publiques vient d'un récepteur dont la fréquence saute de plusieurs points d'un symbole à
l'autre : aucun suivi régulier ne la rattrape, elle reste non lue.

**Fin de trame.** Le CRC de LoRa couvre mal les deux derniers octets. Une trame dont la fin a dû être
corrigée presque partout (cas d'une autre émission par-dessus) est donc comptée « abîmée » même si son CRC
tombe juste : c'est ce qui évitait une fausse lecture dans les essais de chevauchement.

L'ancienne version ne pouvait lire aucune trame réelle : elle ignorait le mot de synchronisation, le quart
de rampe et le vrai codage ; ses tests passaient parce que son émetteur d'essai avait les mêmes erreurs.
Les tests comparent maintenant les symboles à ceux relevés sur de vrais émetteurs.

**Ébauches — rien n'est décodé.** D-STAR, C4FM, DMR, FLEX, Golay, et le bouton de mode
ADS-B 978 MHz sont des modes *prévus* :
aucun décodeur vérifié n'existe encore. Ils sont étiquetés « ébauche » dans les menus, le disent
une fois dans la fenêtre de texte, puis n'affichent plus rien. (Les anciens modules annonçaient
« préambule détecté » dès qu'il y avait du niveau, même sur du bruit.) Liste : `hfdigi.DRAFTS`.
Règle du projet, vérifiée par `tests/test_decoder_audit.py` : **sur du bruit, un silence ou une
porteuse, aucun décodeur n'affiche de message** ; un nouveau décodeur n'entre dans les menus
qu'après avoir lu un signal de référence.

**Olivia et Contestia.** `radiolab/dsp/olivia.py` lit les formats 4/125, 4/250, 8/250, 8/500, 16/500, 16/1000, 32/1000,
4/500, 8/1000 et 64/2000 (tonalités/largeur). Réglage : USB, *Fréquence audio* au milieu du signal (à 100 Hz près). Le
format **automatique** cherche ensemble les sept premiers, les plus employés. Le texte s'affiche par blocs de 2 secondes
(1 seconde pour les formats deux fois plus rapides), depuis le début de l'émission. L'ancien décodeur ne connaissait que
16/1500, un format que personne n'émet, et ne lisait que si l'émission commençait en même temps que l'écoute.

Part du texte juste sur signaux fabriqués, niveau moyen dans 2,5 kHz de bruit (en gras : le plus faible niveau annoncé par
MultiPSK pour ce format) :

| Olivia | -10 dB | -11 dB | -12 dB | -13 dB | -14 dB | -15 dB | -16 dB |
|---|---|---|---|---|---|---|---|
| 8/250 | | | 100 % | | **100 %** | 97 % | 77 % |
| 16/500 | | 100 % | | **100 %** | 99 % | 85 % | 32 % |
| 32/1000 | 100 % | | **100 %** | 100 % | 92 % | 57 % | 2 % |
| 8/500 | | **99 %** | 94 % | 75 % | 18 % | 0 % | |

Contestia, deux fois plus rapide, demande environ 1,5 dB de plus. Une porteuse 10 dB plus forte au milieu des tonalités ne
gêne presque pas ; avec des évanouissements lents, compter 4 à 6 dB de plus. Bruit, porteuse, claquements, souffle variable,
voix, RTTY, morse, autre mode à 16 tonalités : rien n'est écrit. Charge : 1 % d'un cœur par format, 5 % en automatique.
Aucune émission réelle n'a encore servi à la mesure.

**PSK31, PSK63, PSK125.** `radiolab/dsp/psk31.py`. Réglage : USB, *Fréquence audio* sur le signal, à 60 Hz près ; le décodeur
trouve la fréquence exacte, et **PSK automatique** trouve aussi la vitesse. Il choisit le signal le plus proche, y reste
20 secondes après une émission pour attendre la réponse, et relit les 10 dernières secondes à l'ouverture : le début du
message n'est pas perdu, mais le texte peut apparaître 2 à 4 secondes après le début du signal.

Part du texte juste sur signaux fabriqués, niveau dans 2,5 kHz de bruit :

| PSK31 | ancien décodeur | nouveau |
|---|---|---|
| bien calé, 5 / -8 / -10 / -12 dB | 100 / 100 / 95 / 78 % | 100 / 100 / 95 / 78 % |
| à 10 Hz d'écart, 5 dB | 10 % | 100 % |
| à 20, 45 ou 58 Hz d'écart, -10 dB | illisible | 96 à 98 % |

Bruit, voix, morse, télétype, porteuses, NAVTEX, enregistrements réels de FT8 et de WSPR : rien n'est écrit. Un message isolé
de moins de dix lettres environ (« 73 tu ») n'est écrit que s'il suit une émission déjà lue au même endroit. Charge : 2 à 5 %
d'un cœur. Aucune émission réelle n'a encore servi à la mesure.

**RTTY.** `radiolab/dsp/rtty.py`. Réglage : USB, *Fréquence audio* au milieu des deux fréquences ; le décodeur cherche à
100 Hz près et trouve seul le sens (normal ou inversé). **RTTY automatique** trouve aussi la vitesse (45,45, 50 ou 75 bauds)
et l'écart (170, 450 ou 850 Hz, plus celui du champ *Shift RTTY*). Chaque caractère est écrit 0,6 s après sa réception :
le décodeur attend les quatre suivants pour le juger. Pour essayer : la météo marine allemande (DWD), émise jour et nuit sur
4583, 7646 et 10100,8 kHz (50 bauds, 450 Hz) ; avec *Fréquence audio* à 1000 Hz, régler le récepteur 1 kHz plus bas.

Part du texte juste sur signaux fabriqués, niveau dans 2,5 kHz de bruit :

| RTTY 45 bauds, 170 Hz | ancien décodeur | nouveau |
|---|---|---|
| texte continu, 0 / -4 / -6 / -8 dB | 99 / 93 / 81 / 66 % | 100 / 100 / 99 / 93 % |
| tapé au clavier, 10 dB | 0 % | 100 % |
| un seul bit de repos, 10 dB | 0 % | 100 % |
| deux bits de repos, 10 dB | 86 % | 100 % |
| signal décalé de 40 Hz ou sens inversé, 10 dB | 0 à 7 % | 100 % |
| évanouissements sélectifs, 5 dB | 86 % | 98 % |

Bruit, voix, morse, porteuse, PSK et enregistrements réels de FT8 et de WSPR : rien n'est écrit. Une transmission synchrone
(souvent chiffrée) est abandonnée après une quarantaine de caractères sans suite, et la ligne d'état le dit. En mode
automatique, le motif d'attente d'un NAVTEX peut encore donner quelques lettres. Charge : 1 à 2 % d'un cœur en lecture ; en
recherche, 7 % au plus. Aucune émission réelle n'a encore servi à la mesure.

**Licence JS8Call.** Les décodeurs JS8Call et leur table de décompression JSC sont adaptés du
projet JS8Call, distribué sous GNU GPL version 3 ou version ultérieure. Les notices et le texte
complet de la licence sont dans `radiolab/dsp/JS8CALL-NOTICE.md` et
`radiolab/dsp/JS8CALL-COPYING.txt` ; les autres fichiers conservent leur licence d'origine.

**Licence RNNoise.** La réduction de bruit par réseau de neurones est une récriture en NumPy de RNNoise v0.1, dont elle
reprend le réseau entraîné. Licence BSD à trois clauses, texte dans `radiolab/dsp/RNNOISE-COPYING.txt`.

**Protection du son.** Si un décodeur lève une erreur, ou prend durablement plus de 1,5 fois le
temps réel, lui seul est arrêté ; la ligne d'état dit pourquoi et la réception continue. Il
suffit de le resélectionner pour le relancer.

**Météo aviation : METAR, SIGMET, AIRMET.** Ce ne sont pas des signaux radio à part : le programme les repère dans le
texte des autres décodeurs, surtout l'**ACARS** et l'**HFDL**, quand un avion demande la météo. Rien à régler : une liste
apparaît au-dessus du spectre dès qu'il y en a un, avec l'heure de réception et l'avion. Le SIGMET donne la région, le
phénomène, les altitudes, la validité, le déplacement et l'évolution ; une annulation ou un message d'essai est signalé.
Chaque message n'est montré qu'une fois, qu'il arrive lettre par lettre ou coupé en plusieurs blocs ACARS ; si la fin manque,
c'est écrit. Un bloc ACARS dont le contrôle est faux n'est jamais utilisé. (`radiolab/dsp/aviation_text.py`, `metar.py`,
`sigmet.py`.) Vérifié sur des messages écrits au format de l'OACI ; aucun message reçu en vrai n'a encore servi.
**Ces informations ne remplacent pas un service météo officiel.**

**AIS et ACARS : tous les canaux à la fois.** Les navires émettent tour à tour sur deux canaux
(161,975 et 162,025 MHz) ; les avions envoient leurs messages ACARS sur plusieurs fréquences
voisines (en Europe : 131,525 ; 131,725 ; 131,825 ; 131,850 MHz). Quand « AIS » ou « ACARS » est
choisi, RadioLab écoute en parallèle tous les canaux connus qui tombent dans la bande reçue, quel
que soit le mode de réception : il suffit d'accorder vers 162,000 MHz (AIS) ou 131,700 MHz (ACARS).
Chaque ligne décodée porte son canal (`[A]`, `[B]`, `[131,725 MHz]`) et la ligne d'état les
énumère. Huit canaux au plus ; si aucun canal connu n'est dans la bande, seule la fréquence
affichée est écoutée, comme avant (`radiolab/dsp/channels.py`).

**ADS-B : portée.** Le décodeur accepte des préambules plus faibles (c'est le CRC qui décide) et
répare un bit faux d'un message ADS-B long, à condition que l'avion ait déjà été entendu sans
erreur dans la minute : un message réparé ne fait jamais apparaître un avion à lui seul.

**APRS / packet.** Le décodeur travaille en flux (charge constante, quelle que soit la durée
d'écoute), suit l'horloge de chaque station (±2 %) et compare les deux notes avec trois réglages
pour s'accommoder d'une note aiguë plus faible ou plus forte que la grave.
Les stations qui donnent leur position sont placées sur la carte, avec leurs mesures s'il s'agit de
stations météo (voir la section « APRS »).

**PSK31 / PSK63 : squelch.** Rien n'est écrit tant qu'un signal PSK n'est pas reconnu (la ligne
d'état dit « Pas de signal PSK » ou « Signal PSK reconnu »). Le décodeur juge sur la régularité
de la phase des 32 derniers symboles ; à l'ouverture il relit les 24 symboles précédents pour ne
pas perdre le début du texte, et il retient chaque caractère 16 symboles (une demi-seconde en
PSK31) pour ne pas écrire de déchets quand l'émission s'arrête. Mesuré sur 6 minutes de bruit :
0 caractère (avant : jusqu'à 89). En dessous d'environ 5 dB de rapport signal/bruit dans la bande
du signal, le squelch reste fermé : un texte de toute façon illisible n'est plus affiché.

**Morse (CW).** `radiolab/dsp/cw.py` ne compare pas l'enveloppe à un seuil : il cherche la suite de points, de traits et
de silences la plus vraisemblable, à 15 vitesses en parallèle (5 à 60 mots par minute), et suit la note jusqu'à 50 Hz de
la fréquence réglée. Le texte sort avec une à deux secondes de retard, premier signe compris. Mesures sur signaux
fabriqués, part du texte juste, niveau donné touche enfoncée dans 2,5 kHz de bruit :

| Signal | 10 dB | 0 dB | -3 dB | -6 dB | -8 dB | Ancien décodeur, à 0 dB |
|---|---|---|---|---|---|---|
| 20 mots/min | 100 % | 100 % | 100 % | 99 % | 86 % | 27 % |
| 12 mots/min | 100 % | 100 % | 100 % | 100 % | 98 % | 22 % |
| 45 mots/min | 100 % | 100 % | 99 % | 84 % | 65 % | 37 % |
| à la main, durées irrégulières de 20 % | 97 % | 97 % | 86 % | 84 % | 75 % | 28 % |
| évanouissements de 15 dB (7 s) | 99 % | 73 % | 69 % | 57 % | 43 % | 34 % |

Sur 30 minutes de bruit, de porteuse, de claquements ou de souffle variable, rien n'est écrit (ancien décodeur :
800 caractères sur les claquements, 2000 sur le souffle variable). Une voix découpée très régulièrement peut encore donner
quelques lettres (36 par demi-heure sur une voix de synthèse, 378 avant). Avec un **seuil manuel**,
la touche compte comme enfoncée quand l'enveloppe tracée dépasse la ligne : à réserver aux signaux nettement au-dessus du
bruit. Aucune émission réelle n'a encore servi à la mesure.

**Carte commune.** Avions (ADS-B, HFDL), navires (AIS) et stations APRS partagent une carte,
ouverte dans sa fenêtre par le bouton du panneau **ADS-B**. Chaque point reste affiché tant qu'on a de ses nouvelles (5 minutes pour un avion
ADS-B, une heure pour les autres) ; auparavant chaque nouvel avion effaçait les précédents. Les
noms reçus par radio sont affichés comme du texte brut, jamais interprétés par la page.

**Cartes et carte graphique.** Chaque carte (celle-ci et celle de MeshCore) tourne dans son propre processus
(`radiolab/mapwindow.py`). Qt WebEngine, qui les affiche, et le spectre se servent tous deux de la carte
graphique : dans un même programme, ouvrir une carte rendait le spectre et la cascade noirs. Ne pas remettre de
`QWebEngineView` dans la fenêtre principale.

En NFM, cochez dans le panneau de droite : **CTCSS** (tonalité sous-audible affichée),
**DCS** (code numérique, avec correction Golay), **POCSAG** (radiomessagerie 512/1200/2400
bit/s, messages affichés avec RIC et texte), et **Notch 50 Hz** (filtre coupe-bande anti-
ronflette appliqué à l'audio, via `decoders/audiofx.py`). La bibliothèque complète
(`pyphantom/decoders/`) contient aussi ADS-B (1090 MHz, CPR), AIS (162 MHz), ACARS,
RDS/stéréo FM, FEC (Hamming/RS/Viterbi), et les blocs de réduction de bruit.

## Filtres anti-parasites (section « Anti-bruit » et AGC)

Chaque filtre est jugé sur une voix de synthèse (harmoniques dont la note glisse, formants, silences :
`tests_radiolab/audio_signals.py`) et non sur du bruit blanc : on mesure, en dB, la part de la sortie
qui ressemble à la voix contre tout le reste (parasites restants ET voix abîmée).

| Filtre | Ce qu'il fait | Mesuré |
|---|---|---|
| **NB**, noise blanker | Efface les parasites brefs avant le filtre étroit. Compare chaque échantillon à son voisinage (1,6 ms), cherche les impulsions dans l'erreur de prédiction quand une station forte est proche, rebouche les trous par prédiction. | Parasites à 100/s : voix de 6,6 à 26,5 dB (27,1 sans parasite). Station AM 30 dB plus forte à 6 kHz : de 6,6 à 20,4 dB. Sans parasite : rien de changé. |
| **NB secteur** | Efface les bouffées de 0,3 à 2 ms des alimentations, variateurs et lignes, puis rebouche les trous par prédiction. Les repère hors du canal écouté, sur les fréquences les plus calmes du moment : une voix, même forte, ne le déclenche pas. Se met en veille si la bande est trop pleine pour juger. AM, BLU, CW. Son retardé de 10 ms. | Bouffées de 1,2 ms à 100/s : voix BLU de 0 à 18 dB, AM de -1 à 12 dB (le NB ordinaire n'y change rien). Entre deux stations AM 40 dB plus fortes à 9 kHz : de 0 à 14 dB. Sans bouffée : rien de changé. |
| **AM : côté le plus propre** | Une émission AM porte deux fois la même voix. Pour chaque fréquence, garde le côté de la porteuse le moins parasité ; additionne les deux quand ils disent la même chose. Son retardé de 80 ms. | Voix 10 dB plus forte qui déborde d'un côté : de -7 à 22 dB. Sifflement d'un côté : de -7 à 24 dB. Station AM à 5 kHz, 10 dB plus forte : de 2 à 23 dB. Souffle égal des deux côtés : aucun gain. |
| **ANF**, notch automatique | Retire toute porteuse fixe et permanente (une demi-seconde suffit pour la reconnaître) ; affiche les fréquences retirées. | Sifflement 10 dB plus fort que la voix : affaibli de 38 dB, voix de -10 à 15 dB. Voix seule ou morse : rien de changé. |
| **ANF morse** | Retire le morse posé sur une voix, en BLU et en AM. Le reconnaît à sa phase : suivie 2,5 s, celle d'un oscillateur s'additionne, celle d'une voix s'annule. Ne rabote que ce qui dépasse du voisinage : la voix passe entre les signes. Son retardé de 60 ms. | Morse 16 dB plus fort que la voix : de -12 à 11 dB ; deux stations : de -8 à 7 dB ; 35 mots/min : de -6 à 18 dB. Voix seule : rien de changé. À couper sur du chant ou de la musique (note tenue plus d'une seconde) ; sans effet si l'émission dérive de 1 Hz par seconde ou plus. |
| **Notchs de la cascade** | Maj + clic. Autant qu'on veut, taillés dans le filtre de canal : avant la démodulation et l'AGC, d'un seul côté de la porteuse en AM. Son retardé de 60 ms au plus. | Largeur 100 Hz : plus de 75 dB à 10 Hz du centre, rien à 80 Hz. Trois sifflements : voix de -14 à 10 dB. |
| **NR, réseau de neurones** | RNNoise (Mozilla, Xiph.Org) : un petit réseau qui a appris ce qu'est une voix. Précédé de la NR classique à 9 dB. AM, BLU et FM étroite ; en CW la NR classique prend le relais, car il efface le morse et la musique. Son retardé de 20 ms. | Neuf vraies voix dans le souffle, BLU : intelligibilité estimée (STOI) de 0,65 à 0,76 à 0 dB, de 0,73 à 0,83 à 6 dB ; la NR classique donne 0,68 et 0,77. Bon signal (20 dB) : rien de perdu. 5 % d'un cœur. |
| **NR**, réduction de bruit | Gain par fréquence (MMSE-LSA, Wiener ou soustraction spectrale). Inchangée. | +5,7 dB sur une voix à 0 dB de rapport signal/bruit, +11,5 dB sur du morse. |
| **Notch AGC (profond)** | Deux coupe-bande manuels à la suite, avant l'AGC. Largeur = fréquence / Q. | Q = 30 à 1000 Hz : 29 dB à 3 Hz, 3 dB à 25 Hz, rien à 100 Hz. |
| **AGC** | Suit le niveau soutenu, maintient le gain puis le remonte à vitesse constante ; trois vitesses (rapide, moyenne, lente). Un claquement est écrêté sans faire baisser le gain. Son retardé de 4 ms : aucun dépassement. | Remontée du bruit entre deux mots : 5,6 dB (moyenne), 3,8 dB (lente). |
| **Souffle sous la voix** (seuil de l'AGC, section Radio) | Mesure le bruit de la bande à côté du canal, et empêche l'AGC de l'amplifier jusqu'au niveau d'une station quand personne ne parle. 10 dB au départ, 0 pour l'ancien comportement. | Deux secondes après la voix, souffle par rapport à elle : de +4 à -5 dB ; avec la NR, de +3 à -21 dB (l'AGC annulait la NR dans les silences). Voix à 5 dB du bruit : 1 dB de moins. |

Ce que ces filtres remplacent, et pourquoi (mêmes mesures, version précédente) :

- le noise blanker comparait le signal à son niveau médian : au réglage par défaut il effaçait 7 % d'une
  voix **sans aucun parasite** (1 dB au lieu de 27) ;
- le notch automatique (filtre adaptatif LMS) apprenait les voyelles : voix seule, il n'en restait presque
  rien (-10 dB) ; son essai utilisait du bruit blanc à la place d'une voix, et passait ;
- l'AGC remontait le gain dès le début d'un silence : +14 dB de bruit entre deux mots, et une pointe à 25
  fois la cible quand un signal montait brusquement ;
- « Filtre de Kalman », « Filtre de Kalman étendu (EKF) » et l'ancien « Débruitage neuronal (RNNoise) » ont été
  retirés (le réseau proposé aujourd'hui est, lui, le vrai). Les deux premiers étaient un même passe-bas coupant à 305 Hz, mélangé au signal (-3,6 dB sur
  une voix à 12 dB) ; le troisième n'avait rien de neuronal : un passe-bas coupant à 110 Hz (-12 dB).
  La méthode « Adaptatif LMS » de la NR (+0,6 dB, -1,6 dB sur un bon signal) a quitté le menu.

Ces filtres ont aussi été passés sur neuf voix réelles (lecture, discours, chiffres dictés en anglais par six personnes) : sans
parasite, aucun n'abîme la voix, et les gains sont ceux du tableau.

À chaque changement de station, l'AGC prend tout de suite le bon gain : la voix s'entend dès la première demi-seconde, même si
la station est 45 dB plus faible que la précédente (il fallait environ deux secondes).

« Remise à zéro des filtres » coupe d'un coup tout ce panneau et « Tonalité » (l'équivalent du DSP RESET des postes Yaesu).

Comparaison avec un FT-710, d'après le rapport de mesures d'Adam Farson (VA7OJ), <https://www.qsl.net/ab4oj/test/docs/ft710notes.pdf> :

| | FT-710 | PyPhantom |
|---|---|---|
| Flancs du filtre BLU 2,4 kHz (largeur à -60 dB / à -6 dB) | 1,29 | 1,08 |
| Filtre CW 500 Hz / 250 Hz | 1,46 / 1,40 | 1,19 / 1,38 |
| Notch : atténuation | 85 dB (large de 340 Hz), 59 dB (80 Hz) | plus de 75 dB (100 Hz) |

« Anti-fading » (section Radio) fait le contraire de « côté le plus propre » : il garde la bande latérale la plus **forte**.
C'est utile quand l'une s'évanouit, mais si une station déborde d'un côté, c'est elle qu'il choisit (voix de -7 à -12 dB).
L'un exclut donc l'autre.

Limites : les parasites très denses (1000 par seconde) ne sont retirés qu'en partie (voix de -3 à 19 dB) ;
avec une station 40 dB plus forte à 3,5 kHz le gain tombe à 10 dB (de 7 à 17 dB) ; sur un signal très fort
le noise blanker laisse une trace 48 dB sous la voix ; le notch automatique retarde le son de 60 ms et met
une demi-seconde à retirer une porteuse ; en vitesse lente l'AGC met plusieurs secondes à remonter un
signal faible après un signal fort.

## Vérification (développement)

```bat
python tests/test_dsp.py
python tests/test_filters.py
python tests/test_ft8.py
python tests/test_decoders.py
python tests/test_radiolab_port.py
python tests/test_cf32_cat.py
```

Banc de tests pytest (nécessite `pip install pytest` ; aucun besoin de PySide6, un faux Qt
est injecté) — exécuté aussi en CI (`.github/workflows/tests.yml`) :
```bat
python -m pytest tests -q
python -m pytest tests_radiolab -q
```
(les lancer séparément : les deux dossiers contiennent des modules de même nom)

`test_dsp.py` teste hors-ligne les démodulateurs AM/NFM/USB/LSB/CW, le rééchantillonnage,
le spectre et le S-mètre sur des signaux synthétiques. `test_filters.py` vérifie les
filtres en flux (`filters.py`) : sortie identique morcelée ou d'un seul coup, DDC
polyphase, mixer à phase continue, resampling. `test_ft8.py` vérifie la chaîne
FT8 complète : message → CRC → LDPC → audio 8-FSK synthétisé → détection des tons →
bits → LDPC → CRC → message lisible. `test_decoders.py` valide les décodeurs : CRC-16/24
(trame Mode S officielle), CPR ADS-B (aller-retour), position AIS, BitSlicer, BCH/POCSAG,
Golay/DCS, CTCSS, notch AudioFX, trame ADS-B PPM synthétique (DF17 + ICAO), EKF, Hamming.
