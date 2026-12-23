"""Chaîne TETRA salves -> TCH/S -> ACELP -> PCM, avec un flux par timeslot."""
from __future__ import annotations

import collections

import numpy as np

from .tetra_channel import TrafficChannelDecoder
from .tetra_voice import TetraVoiceDecoder


AUTO_TIMESLOT_TIMEOUT = 20


class TetraVoicePipeline:
    def __init__(self, voice=None, timeslot=0):
        self.voice = voice if voice is not None else TetraVoiceDecoder()
        self.traffic = TrafficChannelDecoder()
        self.timeslot = int(timeslot or 0)
        self.enabled = False
        self._auto_timeslot = None
        self._auto_idle = 0
        self._synchronized = False
        self._audio = {ts: collections.deque(maxlen=64) for ts in (1, 2, 3, 4)}

    @property
    def available(self):
        return self.voice.available

    @property
    def last_error(self):
        return self.voice.last_error

    def _reset_stream(self):
        self.traffic.reset()
        self.voice.close()
        self._synchronized = False
        self._auto_timeslot = None
        self._auto_idle = 0
        for queue in self._audio.values():
            queue.clear()

    def set_enabled(self, enabled):
        enabled = bool(enabled)
        if enabled != self.enabled:
            self._reset_stream()
        self.enabled = enabled
        self.voice.set_enabled(enabled)

    def set_timeslot(self, timeslot):
        selected = int(timeslot or 0)
        if selected not in (0, 1, 2, 3, 4):
            raise ValueError("timeslot must be 0 (auto) or 1..4")
        if selected != self.timeslot:
            self.timeslot = selected
            self._auto_timeslot = None
            self._auto_idle = 0
            self.voice.close()
            for queue in self._audio.values():
                queue.clear()

    def _selected_timeslot(self, frames):
        if self.timeslot:
            return self.timeslot
        valid = [frame for frame in frames if not frame["bfi"]]
        if self._auto_timeslot is None:
            if not valid:
                return None
            self._auto_timeslot = int(valid[0]["timeslot"])
            self._auto_idle = 0
            return self._auto_timeslot
        if any(frame["timeslot"] == self._auto_timeslot for frame in valid):
            self._auto_idle = 0
            return self._auto_timeslot
        self._auto_idle += 1
        if self._auto_idle < AUTO_TIMESLOT_TIMEOUT:
            return self._auto_timeslot
        self._auto_timeslot = None
        self._auto_idle = 0
        if valid:
            self._auto_timeslot = int(valid[0]["timeslot"])
            return self._auto_timeslot
        return None

    def process_burst(self, burst):
        if not self.enabled:
            return []
        if not self._synchronized:
            if not isinstance(burst, dict) or burst.get("kind") != "synchro":
                return []
            self.traffic.reset()
            self.voice.close()
            frames = self.traffic.feed_burst(burst)
            if not self.traffic.cell or self.traffic.timeslot not in (1, 2, 3, 4):
                return []
            self._synchronized = True
        else:
            frames = self.traffic.feed_burst(burst)
        if not frames:
            if not self.timeslot:
                self._selected_timeslot([])
            return []
        timeslot = self._selected_timeslot(frames)
        if timeslot is None:
            return []
        selected = [frame for frame in frames if frame["timeslot"] == timeslot]
        if not selected:
            return selected
        audio = self.voice.process_frames(
            [(frame["bits"], frame["bfi"]) for frame in selected],
            timeslot=timeslot,
        )
        if len(audio):
            self._audio[timeslot].append(audio)
        return selected

    def read_audio(self, count, timeslot=None):
        """Lit ``count`` échantillons 8 kHz, en complétant par du silence si nécessaire."""
        count = max(0, int(count))
        selected = timeslot or self.timeslot or self._auto_timeslot
        if not selected or count == 0 or selected not in self._audio:
            return np.zeros(count, dtype=np.float32)
        queue = self._audio[selected]
        output = np.zeros(count, dtype=np.float32)
        position = 0
        while position < count and queue:
            chunk = queue[0]
            take = min(len(chunk), count - position)
            output[position:position + take] = chunk[:take]
            position += take
            if take == len(chunk):
                queue.popleft()
            else:
                queue[0] = chunk[take:]
        return output

    def decode_voice(self, timeslot=None):
        """Vide le tampon audio du timeslot sélectionné, au débit de 8 kHz."""
        selected = timeslot or self.timeslot or self._auto_timeslot
        if not selected or selected not in self._audio:
            return np.zeros(0, dtype=np.float32)
        queue = self._audio[selected]
        if not queue:
            return np.zeros(0, dtype=np.float32)
        chunks = list(queue)
        queue.clear()
        return np.concatenate(chunks).astype(np.float32, copy=False)

    def close(self):
        self._reset_stream()
