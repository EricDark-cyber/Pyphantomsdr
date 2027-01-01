"""L'affichage ne doit jamais gêner la réception.

En Python, un seul fil calcule à la fois.  Quand le tracé de la fenêtre occupe presque tout le fil de l'interface, la réception
passe son temps à attendre son tour : la « charge » grimpe et du signal se perd, sans une opération radio de plus.

    favour_radio()          au lancement : tours de parole courts entre fils ; sous Windows, pas de ralentissement en arrière-plan
    Pace                    cadence du spectre et de la cascade, ajustée au temps que l'interface consomme vraiment
    Sampler, report         diagnostic : où passe le temps de chaque fil (noms de fonctions seulement, rien de ce qui est reçu)
"""
import collections
import os
import platform
import sys
import threading
import time

SWITCH_S = 0.0002                                                 # tour de parole entre fils (5 ms d'origine)


def favour_radio():
    """À appeler une fois, au lancement de l'interface.  Ne fait jamais échouer le programme."""
    sys.setswitchinterval(SWITCH_S)
    if sys.platform != "win32":
        return
    try:
        import ctypes

        class Throttling(ctypes.Structure):
            _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]
        ctypes.windll.winmm.timeBeginPeriod(1)                    # attentes à 1 ms près au lieu de 15
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        wanted = Throttling(1, 0x1 | 0x4, 0)                      # pleine vitesse et minuterie fine, même quand la fenêtre n'est pas devant
        kernel.SetProcessInformation(ctypes.c_void_p(kernel.GetCurrentProcess()), 4, ctypes.byref(wanted), ctypes.sizeof(wanted))
    except Exception:
        pass


class Pace:
    """Cadence du tracé : une image tous les `every` passages de la minuterie (20 par seconde).

    Chaque seconde, le temps de calcul réellement consommé par le fil de l'interface (tracé par Qt compris) est mesuré.  Au-dessus
    de HIGH, l'affichage ralentit ; il n'accélère que si la cadence supérieure tiendrait sous la limite."""
    HIGH, SLOWEST, PERIOD_S = 0.5, 10, 1.0

    def __init__(self):
        self.every, self.busy = 1, 0.0                            # cadence, part du temps consommée par l'interface
        self.enabled = True
        self._count, self._since = 0, None

    def tick(self, now=None, used=None):
        """À chaque passage de la minuterie, dans le fil de l'interface.  Rend True s'il faut tracer une image."""
        now = time.perf_counter() if now is None else now
        used = time.thread_time() if used is None else used
        if self._since is None:
            self._since = (now, used)
        elif now - self._since[0] >= self.PERIOD_S:
            self.busy = (used - self._since[1]) / (now - self._since[0])
            self._since = (now, used)
            self._adjust()
        self._count += 1
        if self._count >= self.every:
            self._count = 0
            return True
        return False

    def _adjust(self):
        if not self.enabled:
            self.every = 1
        elif self.busy > self.HIGH:
            self.every = min(max(self.every + 1, int(round(self.every * self.busy / (0.9 * self.HIGH)))), self.SLOWEST)
        elif self.every > 1 and self.busy * self.every / (self.every - 1) < 0.9 * self.HIGH:
            self.every -= 1

    def status(self):
        return "" if self.every == 1 else "affichage ralenti à %s images/s pour laisser la place à la réception" % ("%.1f" % (20.0 / self.every)).replace(".0", "").replace(".", ",")


class Sampler(threading.Thread):
    """Regarde, cent fois par seconde, ce que fait chaque fil."""

    def __init__(self, seconds=20.0, period=0.010):
        super().__init__(name="diagnostic", daemon=True)
        self.seconds, self.period = float(seconds), float(period)
        self.looks = 0
        self.seen = collections.defaultdict(collections.Counter)  # nom du fil -> « fonction < fonction du programme » : nombre de fois
        self.finished = False

    @staticmethod
    def _where(frame):
        """La fonction en cours, et la fonction du programme qui l'a appelée."""
        name = lambda f: "%s:%s" % (os.path.basename(f.f_code.co_filename), f.f_code.co_name)
        here, ours = name(frame), None
        while frame is not None:
            folder = os.path.basename(os.path.dirname(frame.f_code.co_filename))
            if folder in ("radiolab", "dsp", "sources", "pyphantom", "gui", "cpp_dsp"):
                ours = "%s ligne %d" % (name(frame), frame.f_lineno)
                break
            frame = frame.f_back
        return here if ours is None else "%s  <  %s" % (here, ours)

    def run(self):
        me, end = threading.get_ident(), time.perf_counter() + self.seconds
        while time.perf_counter() < end:
            names = {t.ident: t.name for t in threading.enumerate()}
            for ident, frame in sys._current_frames().items():
                if ident != me:
                    self.seen[names.get(ident, "fil sans nom")][self._where(frame)] += 1
            self.looks += 1
            time.sleep(self.period)
        self.finished = True


def memory_mb():
    """Mémoire occupée par le programme, en Mo, ou None."""
    try:
        if sys.platform != "win32":
            with open("/proc/self/statm") as f:
                return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
        import ctypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [(n, ctypes.c_size_t) for n in (
                "peak", "used", "a", "b", "c", "d", "page", "peak_page")]
        kernel, c = ctypes.windll.kernel32, Counters()
        c.cb = ctypes.sizeof(c)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.K32GetProcessMemoryInfo(ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.byref(c), c.cb)
        return c.used / 1e6
    except Exception:
        return None


def report(sampler, facts):
    """Texte du diagnostic.  `facts` : liste de (libellé, valeur) donnée par l'interface."""
    out = ["Diagnostic de lenteur de PyPhantom SDR", "Ce fichier ne contient que des réglages, des durées et des noms de fonctions : rien de ce qui est reçu.", ""]
    out += ["%-34s %s" % (k + " :", v) for k, v in [("Python", "%s, %s, %d coeurs" % (platform.python_version(), platform.platform(), os.cpu_count() or 0))] + list(facts)]
    for thread in sorted(sampler.seen, key=lambda t: (t != "MainThread", t)):
        out += ["", "Fil « %s » (fonction en cours < fonction du programme)" % thread]
        out += ["  %5.1f %%  %s" % (100.0 * n / max(sampler.looks, 1), what) for what, n in sampler.seen[thread].most_common(25)]
    return "\n".join(out) + "\n"


__all__ = ["favour_radio", "Pace", "Sampler", "report", "memory_mb"]
