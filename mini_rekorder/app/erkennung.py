"""Bewegung, Personenerkennung und Bestätigung über mehrere Bilder.

Zwei Modelle: NanoDet-Plus-m sucht laufend (schnell) und darf schon bei einem schwachen Verdacht
anschlagen. Ob es wirklich eine Person ist, entscheidet D-FINE-N (langsamer, irrt sich viel seltener).
"""
import os
import threading
from collections import deque

import numpy as np
from PIL import Image

GROESSE = 416
MITTEL = np.array([103.53, 116.28, 123.675], np.float32)
STREUUNG = np.array([57.375, 57.12, 58.395], np.float32)


def _raster():
    punkte = []
    for schritt in (8, 16, 32, 64):
        n = -(-GROESSE // schritt)
        y, x = np.mgrid[:n, :n]
        punkte.append(np.stack([x.ravel(), y.ravel(), np.ones(n * n)], 1) * schritt)
    return np.concatenate(punkte).astype(np.float32)


class Personenerkennung:
    """Ein Modell für alle Kameras; es rechnet immer nur eine auf einmal."""

    def __init__(self, ordner="/modell"):
        import onnxruntime as ort

        ort.set_default_logger_severity(3)
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        o.inter_op_num_threads = 1
        o.enable_cpu_mem_arena = False
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._modell, self._genau = (
            ort.InferenceSession(os.path.join(ordner, d), o, providers=["CPUExecutionProvider"])
            for d in ("nanodet-plus-m_416.onnx", "dfine-nano.onnx"))
        self._raster = _raster()
        self._sperre = threading.Lock()

    @staticmethod
    def _vorbereiten(bild, ausschnitt):
        x0, y0, x1, y1 = ausschnitt
        teil = Image.fromarray(bild[y0:y1, x0:x1])
        f = min(GROESSE / teil.width, GROESSE / teil.height)
        b, h = max(1, round(teil.width * f)), max(1, round(teil.height * f))
        flaeche = np.full((GROESSE, GROESSE, 3), 114, np.uint8)
        flaeche[:h, :b] = np.asarray(teil.resize((b, h), Image.BILINEAR))
        return flaeche, f

    def wirklich(self, bild, kasten):
        """Gegenprüfung: Wie sicher ist im Kasten und seiner Umgebung wirklich eine Person?"""
        hoehe, breite = bild.shape[:2]
        x0, y0, x1, y1 = kasten
        seite = int(min(max((x1 - x0) * 1.6, (y1 - y0) * 1.6, hoehe * 0.6), hoehe))
        links = int(np.clip((x0 + x1) / 2 - seite / 2, 0, breite - seite))
        oben = int(np.clip((y0 + y1) / 2 - seite / 2, 0, hoehe - seite))
        flaeche, _ = self._vorbereiten(bild, (links, oben, links + seite, oben + seite))
        x = (flaeche.transpose(2, 0, 1)[None] / 255).astype(np.float32)
        with self._sperre:
            punkte = self._genau.run(["logits"], {"pixel_values": x})[0][0, :, 0]
        return float(1 / (1 + np.exp(-punkte.max())))

    def beste_person(self, bild, ausschnitt):
        """(Sicherheit, Kasten in Bildpunkten) der sichersten Person im Ausschnitt eines RGB-Bilds."""
        x0, y0, x1, y1 = ausschnitt
        flaeche, f = self._vorbereiten(bild, ausschnitt)
        x = ((flaeche[:, :, ::-1] - MITTEL) / STREUUNG).transpose(2, 0, 1)[None].astype(np.float32)
        with self._sperre:
            aus = self._modell.run(None, {"data": x})[0][0]
        i = int(aus[:, 0].argmax())
        cx, cy, schritt = self._raster[i]
        rand = aus[i, 80:].reshape(4, 8)
        rand = np.exp(rand - rand.max(1, keepdims=True))
        links, oben, rechts, unten = (rand / rand.sum(1, keepdims=True)) @ np.arange(8) * schritt
        kasten = (
            int(np.clip(x0 + (cx - links) / f, x0, x1)),
            int(np.clip(y0 + (cy - oben) / f, y0, y1)),
            int(np.clip(x0 + (cx + rechts) / f, x0, x1)),
            int(np.clip(y0 + (cy + unten) / f, y0, y1)),
        )
        return float(aus[i, 0]), kasten


class Bewegung:
    """Vergleicht verkleinerte Graubilder mit einem langsam mitlernenden Hintergrund."""

    BREITE, HOEHE = 160, 90

    def __init__(self, unterschied=20, anteil=0.004):
        self.unterschied, self.anteil = unterschied, anteil
        self._grund = None

    def pruefen(self, grau):
        """Maske der veränderten Punkte oder None. Lichtwechsel im ganzen Bild gelten als Bewegung ohne Ort."""
        grau = grau.astype(np.float32)
        if self._grund is None:
            self._grund = grau
            return None
        maske = np.abs(grau - self._grund) > self.unterschied
        anteil = maske.mean()
        if anteil > 0.6:
            self._grund = grau
            return np.zeros_like(maske)
        self._grund += (grau - self._grund) * 0.05
        return maske if anteil >= self.anteil else None


def ausschnitt(maske, breite, hoehe):
    """Quadrat um die Bewegung, damit auch entfernte Personen groß genug sind. Sonst das ganze Bild."""
    ganz = (0, 0, breite, hoehe)
    if maske is None or not maske.any():
        return ganz
    ys, xs = np.where(maske.any(1))[0], np.where(maske.any(0))[0]
    fx, fy = breite / maske.shape[1], hoehe / maske.shape[0]
    x0, x1, y0, y1 = xs[0] * fx, (xs[-1] + 1) * fx, ys[0] * fy, (ys[-1] + 1) * fy
    seite = int(max((x1 - x0) * 1.4, (y1 - y0) * 1.4, hoehe * 0.6))
    if seite >= hoehe:
        seite = hoehe
        if (x1 - x0) > hoehe:
            return ganz
    links = int(np.clip((x0 + x1) / 2 - seite / 2, 0, breite - seite))
    oben = int(np.clip((y0 + y1) / 2 - seite / 2, 0, hoehe - seite))
    return links, oben, links + seite, oben + seite


def bewegt_sich(maske, kasten, breite, hoehe):
    """Liegt Bewegung im Kasten? So zählt eine Jacke am Haken nicht, wenn sich woanders etwas bewegt."""
    if maske is None:
        return False
    fx, fy = maske.shape[1] / breite, maske.shape[0] / hoehe
    x0, y0, x1, y1 = int(kasten[0] * fx), int(kasten[1] * fy), int(kasten[2] * fx) + 1, int(kasten[3] * fy) + 1
    teil = maske[y0:y1, x0:x1]
    return bool(teil.size and teil.mean() > 0.03)


class Bestaetigung:
    """Meldet eine Person nach mehreren gegengeprüften Treffern und beendet das Ereignis nach einer Pause.

    Kleine, halb verdeckte oder fast stillstehende Personen erreichen im schnellen Modell oft nur 30 bis 50 %.
    Darum genügt für einen Verdacht schon ein Teil der Schwelle; dafür zählt nur, was die Gegenprüfung bestätigt.
    """

    VERDACHT = 0.6  # Anteil der eingestellten Schwelle
    WIRKLICH = 0.5  # so sicher muss die Gegenprüfung sein

    def __init__(self, schwelle=0.5, treffer=2, fenster=4.0, pause=10.0, erholung=1.0):
        self.schwelle, self.treffer, self.fenster, self.pause = schwelle, treffer, fenster, pause
        self.erholung = erholung  # nach einem Nein so lange nicht wieder gegenprüfen, das spart Rechenzeit
        self._zeiten = deque()
        self._erst_ab = float("-inf")
        self.aktiv = False
        self.zuletzt = self.beginn = 0.0

    def verdacht(self, sicherheit, bewegt):
        """Schwache Treffer zählen nur mit Bewegung, sonst hielte eine Figur neben der Tür alles offen."""
        return bewegt and sicherheit >= self.schwelle * self.VERDACHT

    def neu(self, zeit, sicherheit, bewegt, gegenpruefung):
        """Gibt 'start', 'ende', 'treffer', 'nein' oder None zurück. gegenpruefung() liefert die zweite Meinung."""
        if self.aktiv:
            if sicherheit >= self.schwelle or self.verdacht(sicherheit, bewegt):
                self.zuletzt = zeit
            return self.takt(zeit)
        while self._zeiten and zeit - self._zeiten[0] > self.fenster:
            self._zeiten.popleft()
        if zeit < self._erst_ab or not self.verdacht(sicherheit, bewegt):
            return None
        if gegenpruefung() < self.WIRKLICH:
            self._erst_ab = zeit + self.erholung
            return "nein"
        self._zeiten.append(zeit)
        if len(self._zeiten) < self.treffer:
            return "treffer"
        self.beginn = self._zeiten[0]
        self._zeiten.clear()
        self.aktiv, self.zuletzt = True, zeit
        return "start"

    def takt(self, zeit):
        if self.aktiv and zeit - self.zuletzt > self.pause:
            self.aktiv = False
            return "ende"
        return None
