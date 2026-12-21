"""Signaux d'essai pour les filtres audio : voix de synthèse, télégraphie, mesures de qualité.

La voix de synthèse a ce qui distingue une vraie voix d'un bruit ou d'une porteuse : des harmoniques dont la note
glisse et tremble, des formants qui changent à chaque syllabe, des silences.  Un filtre qui « marche » sur du bruit
blanc peut la détruire : c'est elle qu'il faut lui présenter."""
import numpy as np

VOWELS = [(730, 1090, 2440), (270, 2290, 3010), (300, 870, 2240), (530, 1840, 2480), (570, 840, 2410), (440, 1020, 2240), (390, 1990, 2550)]

def voice(seconds, fs, seed=0):
    """Voix de synthèse : harmoniques d'une note qui varie, formants qui changent à chaque syllabe, silences, consonnes soufflées."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    t = np.arange(n) / fs
    f0 = 115 + 18 * np.sin(2 * np.pi * 0.6 * t + rng.uniform(0, 6)) + 9 * np.sin(2 * np.pi * 2.3 * t)
    wob = np.cumsum(rng.standard_normal(n)) ; wob -= np.convolve(wob, np.ones(int(0.25 * fs)) / int(0.25 * fs), "same")   # tremblement naturel de la note
    f0 = f0 * (1.0 + 0.012 * wob / (np.std(wob) + 1e-12))
    phase = 2 * np.pi * np.cumsum(f0) / fs
    env = np.zeros(n); F = np.zeros((3, n)); frica = np.zeros(n)
    pos = int(0.05 * fs)
    while pos < n:
        dur = int(rng.uniform(0.12, 0.30) * fs)
        gap = int(rng.uniform(0.03, 0.12) * fs)
        end = min(pos + dur, n)
        k = np.arange(end - pos)
        env[pos:end] = np.sin(np.pi * k / max(end - pos, 1)) ** 0.6 * rng.uniform(0.5, 1.0)
        v = VOWELS[rng.integers(len(VOWELS))]
        for i in range(3):
            F[i, pos:min(end + gap, n)] = v[i]
        if rng.random() < 0.35:                                # consonne soufflée dans le silence qui suit
            a, b = end, min(end + gap, n)
            frica[a:b] = 0.25 * np.hanning(max(b - a, 1))[:b - a]
        pos = end + gap
    F[:, F[0] == 0] = 500.0
    x = np.zeros(n)
    for h in range(1, 27):
        fh = h * f0
        amp = sum(np.exp(-0.5 * ((fh - F[i]) / (90.0 + 40 * i)) ** 2) * (1.0, 0.6, 0.35)[i] for i in range(3)) + 0.02
        amp = np.where(fh < 0.45 * fs, amp, 0.0)
        x += amp * np.sin(h * phase) / np.sqrt(h)
    x *= env
    noise = rng.standard_normal(n)
    spec = np.fft.rfft(noise); f = np.fft.rfftfreq(n, 1 / fs)
    spec[(f < 1800) | (f > 3200)] = 0
    x += frica * np.fft.irfft(spec, n) * 3.0
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12)

def morse(seconds, fs, tone=700.0, wpm=20, seed=0):
    rng = np.random.default_rng(seed)
    dot = 1.2 / wpm
    n = int(seconds * fs)
    key = np.zeros(n); pos = int(0.1 * fs)
    while pos < n:
        dur = int((dot if rng.random() < 0.5 else 3 * dot) * fs)
        key[pos:pos + dur] = 1.0
        pos += dur + int(dot * fs * rng.choice([1, 1, 1, 3, 7]))
    k = int(0.005 * fs); key = np.convolve(key, np.hanning(k) / np.hanning(k).sum(), "same")   # fronts de 5 ms
    x = key * np.sin(2 * np.pi * tone * np.arange(n) / fs)
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12)

def band_noise(n, fs, lo=300.0, hi=2700.0, seed=1):
    """Bruit blanc limité à la bande audio d'un récepteur BLU, de puissance 1."""
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(n)); f = np.fft.rfftfreq(n, 1 / fs)
    spec[(f < lo) | (f > hi)] = 0
    x = np.fft.irfft(spec, n)
    return x / np.sqrt(np.mean(x ** 2))

def sdr_db(out, clean, fs, max_delay_s=0.15, skip_s=1.0):
    """Rapport signal utile / tout le reste, en dB : la part de `out` qui ressemble à `clean` (au meilleur retard et au
    meilleur gain) contre ce qui reste (bruit non retiré ET signal abîmé).  Retourne (dB, retard en s)."""
    n = min(len(out), len(clean)); a = int(skip_s * fs)
    out, clean = np.asarray(out[:n], float), np.asarray(clean[:n], float)
    best = (-99.0, 0.0)
    m = n - a - int(max_delay_s * fs)
    ref = clean[a:a + m]
    X = np.fft.rfft(ref, 2 * m); Y = np.fft.rfft(out[a:a + m + int(max_delay_s * fs)], 2 * m)
    corr = np.fft.irfft(Y * np.conj(X), 2 * m)[:int(max_delay_s * fs)]
    d = int(np.argmax(np.abs(corr)))
    y = out[a + d:a + d + m]
    g = np.dot(y, ref) / (np.dot(ref, ref) + 1e-30)
    resid = y - g * ref
    return 10 * np.log10((g * g * np.dot(ref, ref) + 1e-30) / (np.dot(resid, resid) + 1e-30)), d / fs

def run(obj, x, block=625):
    out = [obj.process(x[i:i + block].astype(np.float32)) for i in range(0, len(x), block)]
    return np.concatenate([np.asarray(o, dtype=np.float64) for o in out])

def tone_level(x, f, fs, skip_s=1.0):
    """Amplitude de la composante à f Hz (détection synchrone sur la fin du signal)."""
    a = int(skip_s * fs); seg = np.asarray(x[a:], float)
    t = np.arange(len(seg)) / fs
    return 2 * abs(np.mean(seg * np.exp(-2j * np.pi * f * t)))
