"""Vorlauf im Arbeitsspeicher und Clips ohne Umrechnen des Videos."""
import gc
import logging
import os
import time
from collections import deque
from fractions import Fraction
from typing import NamedTuple

import av
import numpy as np

log = logging.getLogger("clip")
HOECHSTENS_BYTES = 48 * 1024 * 1024  # Notbremse für den Vorlauf je Kamera


class Paket(NamedTuple):
    zeit: float
    daten: bytes
    pts: int
    dts: int
    dauer: int
    schluessel: bool
    video: bool


class Vorlauf:
    """Hält die letzten Sekunden bereit. Beginnt immer mit einem vollständigen Bild."""

    def __init__(self, sekunden):
        self.sekunden = sekunden
        self._pakete = deque()
        self.bytes = 0

    def dazu(self, p):
        if not self._pakete and not (p.video and p.schluessel):
            return
        self._pakete.append(p)
        self.bytes += len(p.daten)
        if p.video and p.schluessel:
            self._kuerzen(p.zeit - self.sekunden)

    def _kuerzen(self, grenze):
        schluessel = [i for i, p in enumerate(self._pakete) if p.video and p.schluessel]
        weg = 0
        for i in schluessel[1:]:
            rest_zu_gross = self.bytes - sum(len(self._pakete[j].daten) for j in range(weg)) > HOECHSTENS_BYTES
            if self._pakete[i].zeit <= grenze or rest_zu_gross:
                weg = i
            else:
                break
        for _ in range(weg):
            self.bytes -= len(self._pakete.popleft().daten)

    def ab(self, zeit):
        """Alle Pakete ab dem letzten vollständigen Bild vor dem Zeitpunkt."""
        start = 0
        for i, p in enumerate(self._pakete):
            if p.video and p.schluessel:
                if p.zeit > zeit:
                    break
                start = i
        return list(self._pakete)[start:]


def glaetten(zeiten, fenster=45, luecke=1.5):
    """Gleichmäßige Bildzeiten (Sekunden) aus den oft springenden Zeitangaben der Kamera.

    Manche Kameras geben mehreren Bildern dieselbe Zeit und machen dann eine Pause; das Video ruckelt, obwohl
    alle Bilder da sind. Je Bild zählt die Ausgleichsgerade durch seine Nachbarn. Echte Aussetzer bleiben Pausen.
    """
    zeiten = np.asarray(zeiten, float)
    neu = zeiten.copy()
    grenzen = [0, *(np.flatnonzero(np.diff(zeiten) > luecke) + 1), len(zeiten)]
    for von, bis in zip(grenzen, grenzen[1:]):
        for i in range(von, bis):
            a, b = max(von, i - fenster), min(bis, i + fenster + 1)
            if b - a < 3:
                continue
            x = np.arange(a, b) - i
            y = zeiten[a:b]
            xm, ym = x.mean(), y.mean()
            neu[i] = ym - xm * ((x - xm) @ (y - ym)) / ((x - xm) @ (x - xm))
    return neu - neu[0] if len(neu) else neu


def _bildzeiten(teil):
    """Neue Zeit für jedes Bild oder None, wenn sich nichts glätten lässt."""
    with av.open(teil) as ein:
        video = ein.streams.video[0]
        zeiten = []
        for p in ein.demux(video):
            if p.dts is None:
                continue
            if p.pts != p.dts:
                return None  # Bilder in anderer Reihenfolge, die Zeiten gehören dann so
            zeiten.append(p.dts)
        takt = []
        for t in np.rint(glaetten(np.array(zeiten) * float(video.time_base)) / float(video.time_base)):
            takt.append(max(int(t), takt[-1] + 1 if takt else 0))
        return takt


def _fertigstellen(teil, ziel):
    """Aus der absturzsicheren Teildatei eine normale MP4 machen, die jedes Handy flüssig abspielt."""
    neu = ziel + ".neu"
    takt = _bildzeiten(teil)
    n = 0
    with av.open(teil) as ein, av.open(neu, "w", format="mp4", options={"movflags": "faststart"}) as aus:
        spuren = {s.index: aus.add_stream_from_template(s) for s in ein.streams if s.type in ("video", "audio")}
        for p in ein.demux():
            if p.dts is None or p.stream_index not in spuren:
                continue
            if takt and p.stream.type == "video":
                p.dts = p.pts = takt[n]
                p.duration = takt[n + 1] - takt[n] if n + 1 < len(takt) else p.duration
                n += 1
            p.stream = spuren[p.stream_index]
            aus.mux(p)
    os.replace(neu, ziel)
    os.remove(teil)


def reste_retten(ordner):
    """Nach einem Absturz oder Stromausfall: angefangene Clips fertigstellen."""
    for wurzel, _, dateien in os.walk(ordner):
        for d in dateien:
            pfad = os.path.join(wurzel, d)
            if d.endswith(".neu"):
                os.remove(pfad)
            elif d.endswith(".teil"):
                try:
                    _fertigstellen(pfad, pfad[: -len(".teil")] + ".mp4")
                    log.info("Angefangenen Clip gerettet: %s", d)
                except (av.FFmpegError, OSError, ValueError):
                    os.remove(pfad)
                    log.warning("Angefangener Clip war unlesbar und wurde entfernt: %s", d)


class Clip:
    """Schreibt Pakete in eine Teildatei; beim Schließen entsteht die fertige MP4."""

    def __init__(self, ordner, beginn, video, audio=None):
        self.person = False
        tag = time.strftime("%Y-%m-%d", time.localtime(beginn))
        self._ordner = os.path.join(ordner, tag)
        os.makedirs(self._ordner, exist_ok=True)
        self._stamm = time.strftime("%H-%M-%S", time.localtime(beginn))
        n = 1
        while any(f.startswith(self._stamm + "_") for f in os.listdir(self._ordner)):
            n += 1
            self._stamm = time.strftime("%H-%M-%S", time.localtime(beginn)) + f"-{n}"
        self._teil = os.path.join(self._ordner, f"{self._stamm}_bewegung.teil")
        self._aus = av.open(self._teil, "w", format="mp4", options={"movflags": "frag_keyframe+empty_moov+default_base_moof"})
        self._video = self._aus.add_stream_from_template(video)
        if video.codec_context.name == "hevc":
            self._video.codec_context.codec_tag = "hvc1"  # sonst spielt das iPhone nichts ab
        self._video_tb = video.time_base
        self._audio = self._ton = None
        if audio is not None:
            self._ton = av.CodecContext.create(audio.codec_context.name, "r")
            self._ton.sample_rate = audio.codec_context.sample_rate
            self._ton.layout = "mono"
            self._audio = self._aus.add_stream("aac", rate=16000, layout="mono", bit_rate=32000)
            self._umsetzer = av.AudioResampler(format="fltp", layout="mono", rate=16000)
            self._audio_tb = audio.time_base
        self._null = None
        self._letzte_dts = None
        self._ton_probe = None

    def schreiben(self, p):
        if p.video:
            if self._null is None:
                self._null = p.dts
                self._null_zeit = p.zeit
            dts = p.dts - self._null
            if self._letzte_dts is not None and dts <= self._letzte_dts:
                dts = self._letzte_dts + 1  # manche Kameras springen mit der Uhr
            self._letzte_dts = dts
            neu = av.Packet(p.daten)
            neu.time_base = self._video_tb
            neu.dts, neu.pts = dts, max(dts, p.pts - self._null)
            neu.duration = p.dauer or 0
            neu.is_keyframe = p.schluessel
            neu.stream = self._video
            self._aus.mux(neu)
        elif self._audio is not None and self._null is not None:
            self._ton_schreiben(p)

    def _ton_schreiben(self, p):
        for bild in self._ton.decode(av.Packet(p.daten)):
            if self._ton_probe is None:
                self._ton_probe = max(0, int((p.zeit - self._null_zeit) * 16000))
            bild.pts = None
            for r in self._umsetzer.resample(bild):
                r.pts, r.time_base = self._ton_probe, Fraction(1, 16000)
                self._ton_probe += r.samples
                self._aus.mux(self._audio.encode(r))

    def als_person(self):
        """Der Dateiname sagt, wie lange der Clip aufbewahrt wird, auch nach einem Absturz."""
        if not self.person:
            self.person = True
            neu = os.path.join(self._ordner, f"{self._stamm}_person.teil")
            os.rename(self._teil, neu)
            self._teil = neu

    def schliessen(self):
        """Gibt den Pfad der fertigen Datei zurück oder None, wenn nichts ankam."""
        if self._audio is not None:
            self._aus.mux(self._audio.encode(None))
            self._umsetzer = None
            gc.collect()  # der Umsetzer hält sonst je Clip vier Threads fest
        self._aus.close()
        ziel = self._teil[: -len(".teil")] + ".mp4"
        if self._null is None:
            os.remove(self._teil)
            return None
        _fertigstellen(self._teil, ziel)
        return ziel
