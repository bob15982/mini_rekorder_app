"""Eine Kamera: verbinden, Vorlauf halten, Bewegung und Personen erkennen, Clips schreiben."""
import ctypes
import io
import logging
import os
import threading
import time
import uuid

import av
import numpy as np
from PIL import Image

from clip import Clip, Paket, Vorlauf
from erkennung import Bestaetigung, Bewegung, ausschnitt, bewegt_sich

UNENDLICH = float("inf")
CLIP_HOECHSTENS = 300  # Sekunden, danach beginnt nahtlos eine neue Datei
BILDABSTAND = 0.2  # Bewegung: 5 Bilder pro Sekunde
ERKENNUNGSABSTAND = 0.4  # Personen: höchstens 2,5 Bilder pro Sekunde
BILDBREITE = 640
SPEICHER_FREIGEBEN = ctypes.CDLL(None).malloc_trim  # gibt nach jedem Clip ungenutzten Speicher ans System zurück


def wanduhr(zeit):
    """Intern zählt die Laufzeituhr, damit ein Stellen der Uhr keine Aufnahme durcheinanderbringt."""
    return time.time() - (time.monotonic() - zeit)


class Kamera:
    def __init__(self, k, o, personen, melden, ordner, fertigsteller):
        self.k, self.o, self._personen, self._melden = k, o, personen, melden
        self.ordner = os.path.join(ordner, k.name)
        self._fertigsteller = fertigsteller
        self.log = logging.getLogger(k.name)
        self._scharf = threading.Event()
        self._scharf_seit = 0.0
        self._ende = False
        self._bild_da = {}  # Strom -> Zeitpunkt des letzten Pakets
        self._sperre = threading.Lock()
        self._ab = self._bis = None  # gewünschte Aufnahme
        self._person = False
        self._clip = None
        self._clip_seit = 0.0
        self._bestes = (0.0, None)
        self._platz = threading.Condition()
        self._auftrag = None
        self._threads = []

    # --- Steuerung ---------------------------------------------------------

    def starten(self):
        stroeme = [(self.k.aufnahme, True, self.k.erkennung == self.k.aufnahme)]
        if self.k.erkennung != self.k.aufnahme:
            stroeme.append((self.k.erkennung, False, True))
        self._stroeme = [s[0] for s in stroeme]
        for s in stroeme:
            self._threads.append(threading.Thread(target=self._strom_schleife, args=s, daemon=True, name=f"{self.k.name}-{s[0]}"))
        self._threads.append(threading.Thread(target=self._erkennen, daemon=True, name=f"{self.k.name}-erkennung"))
        for t in self._threads:
            t.start()

    def scharf(self, an):
        if an and not self._scharf.is_set():
            self._scharf_seit = time.monotonic()
            self._bild_da.clear()
            self._scharf.set()
        elif not an:
            self._scharf.clear()

    def aufnehmen(self):
        """Aufnahme auf Wunsch: Vorlauf und Nachlauf wie bei einer Bewegung."""
        if not self._laeuft():
            self.log.info("Aufnahme auf Wunsch geht nur, solange scharf ist")
            return
        jetzt = time.monotonic()
        self.log.info("Aufnahme auf Wunsch")
        self._wunsch(jetzt - self.o.vorlauf, jetzt + self.o.nachlauf, False)

    def beenden(self):
        self._ende = True
        self._scharf.set()
        for t in self._threads:
            t.join(12)

    @property
    def lebt(self):
        """Falsch, wenn intern etwas abgestürzt ist. Eine ausgefallene Kamera zählt nicht dazu."""
        return all(t.is_alive() for t in self._threads)

    @property
    def gestoert(self):
        """Scharf, aber seit 45 Sekunden fehlt ein Bild."""
        if not self._scharf.is_set():
            return False
        jetzt = time.monotonic()
        return any(jetzt - self._bild_da.get(s, self._scharf_seit) > 45 for s in self._stroeme)

    def _laeuft(self):
        return self._scharf.is_set() and not self._ende

    # --- Videoströme -------------------------------------------------------

    def _strom_schleife(self, strom, aufnehmen, erkennen):
        warten = 1
        while not self._ende:
            self._scharf.wait()
            if self._ende:
                return
            begonnen = time.monotonic()
            try:
                self._strom_lesen(strom, aufnehmen, erkennen)
                grund = "Verbindung beendet"
            except av.FFmpegError as e:
                grund = e.strerror  # nur der Grund: str(e) enthielte Adresse und Passwort
            except Exception as e:
                grund = type(e).__name__
                self.log.exception("Unerwarteter Fehler in %s", strom) if not isinstance(e, OSError) else None
            finally:
                if aufnehmen:
                    self._clip_zu()
            if not self._laeuft():
                warten = 1
                continue
            warten = 1 if time.monotonic() - begonnen > 60 else min(warten * 2, 30)
            self.log.warning("%s: %s. Neuer Versuch in %d s", strom, grund, warten)
            ende = time.monotonic() + warten
            while self._laeuft() and time.monotonic() < ende:
                time.sleep(0.2)

    def _strom_lesen(self, strom, aufnehmen, erkennen):
        optionen = {"rtsp_transport": "tcp"}
        with av.open(self.k.url(strom), options=optionen, timeout=(10, 10)) as quelle:
            video = quelle.streams.video[0]
            ton = quelle.streams.audio[0] if aufnehmen and self.o.ton and quelle.streams.audio else None
            self.log.info("%s verbunden (%s, %dx%d)", strom, video.codec_context.name, video.width, video.height)
            vorlauf = Vorlauf(self.o.vorlauf + 6)  # 6 s Reserve, bis eine Person bestätigt ist
            bewegung = Bewegung()
            if erkennen:
                video.codec_context.thread_count = 1
            naechstes = 0.0
            for paket in quelle.demux([s for s in (video, ton) if s]):
                if not self._laeuft():
                    return
                if paket.dts is None:
                    continue
                jetzt = time.monotonic()
                ist_video = paket.stream_index == video.index
                if ist_video:
                    self._bild_da[strom] = jetzt
                if aufnehmen:
                    p = Paket(jetzt, bytes(paket), paket.pts if paket.pts is not None else paket.dts,
                              paket.dts, paket.duration, paket.is_keyframe, ist_video)
                    vorlauf.dazu(p)
                    self._aufnehmen(p, vorlauf, video, ton)
                if erkennen and ist_video:
                    try:
                        bilder = paket.decode()
                    except av.InvalidDataError:
                        continue  # ein beschädigtes Bild, das nächste ist wieder gut
                    if bilder and jetzt >= naechstes:
                        naechstes = jetzt + BILDABSTAND * 0.9
                        self._bild(bilder[-1], jetzt, bewegung)

    # --- Aufnahme ----------------------------------------------------------

    def _person_weg(self, bis):
        with self._sperre:
            # Der laufende Clip bleibt ein Personen-Clip; erst ein neuer Abschnitt zählt wieder als Bewegung
            self._bis, self._person = bis, False

    def _wunsch(self, ab, bis, person):
        with self._sperre:
            if self._bis is None:
                self._ab, self._bis, self._person = ab, bis, person
            else:
                self._person |= person
                # Eine laufende Person hält die Aufnahme offen, Bewegung darf sie nicht verkürzen
                self._bis = bis if person else max(self._bis, bis)

    def _aufnehmen(self, p, vorlauf, video, ton):
        with self._sperre:
            ab, bis, person = self._ab, self._bis, self._person
            if bis is not None and p.zeit > bis:
                self._ab = self._bis = None
                bis = None
        if bis is None:
            self._clip_zu()
            return
        neuer_abschnitt = self._clip and p.video and p.schluessel and p.zeit - self._clip_seit > CLIP_HOECHSTENS
        if neuer_abschnitt:
            self._clip_zu()
        if self._clip is None:
            pakete = [p] if neuer_abschnitt else vorlauf.ab(ab)
            if not pakete or not (pakete[0].video and pakete[0].schluessel):
                return  # noch kein vollständiges Bild da
            self._clip = Clip(self.ordner, wanduhr(pakete[0].zeit), video, ton)
            self._clip_seit = p.zeit
            for q in pakete:
                self._clip.schreiben(q)
        else:
            self._clip.schreiben(p)
        if person:
            self._clip.als_person()

    def _clip_zu(self):
        clip, self._clip = self._clip, None
        if clip:
            bild = self._bestes[1] if clip.person else None
            self._fertigsteller.submit(self._clip_fertig, clip, bild)

    def _clip_fertig(self, clip, bild):
        try:
            pfad = clip.schliessen()
            if pfad and bild:
                with open(pfad[:-4] + ".jpg", "wb") as f:
                    f.write(bild)
            if pfad:
                self.log.info("Clip gespeichert: %s", os.path.basename(pfad))
                self._melden(self.k.name, "clip", {"datei": pfad, "person": clip.person})
        except Exception:
            self.log.exception("Clip konnte nicht fertiggestellt werden")
        SPEICHER_FREIGEBEN(0)

    # --- Erkennung ---------------------------------------------------------

    def _bild(self, bild, jetzt, bewegung):
        grau = bild.reformat(bewegung.BREITE, bewegung.HOEHE, "gray", interpolation="AREA").to_ndarray()
        maske = bewegung.pruefen(grau)
        if maske is not None:
            self._bewegt = jetzt
            if self.k.bewegung_tage and maske.any():
                self._wunsch(jetzt - self.o.vorlauf, jetzt + self.o.nachlauf, False)
        with self._platz:
            alt = self._auftrag
            if maske is not None and alt is not None and alt[2] is not None:
                maske = maske | alt[2]
            if maske is None and alt is not None:
                maske = alt[2]
            holen = self._will_bild(jetzt)
            if holen:
                breite = min(BILDBREITE if bild.width <= 1024 else 1280, bild.width)
                rgb = bild.reformat(breite, round(bild.height * breite / bild.width / 2) * 2, "rgb24").to_ndarray()
                self._auftrag = (jetzt, rgb, maske)
                self._platz.notify()

    _bewegt = -UNENDLICH
    _person_da = False

    def _will_bild(self, jetzt):
        return jetzt - self._bewegt < 1.5 or self._person_da

    def _erkennen(self):
        pruefung = Bestaetigung(self.o.schwelle)
        kasten = ereignis = None
        fehlschlaege = 0
        wirklich = 0.0
        notiert = -UNENDLICH
        while not self._ende:
            with self._platz:
                if self._auftrag is None:
                    self._platz.wait(1)
                auftrag, self._auftrag = self._auftrag, None
            jetzt = time.monotonic()
            if not self._laeuft():
                was = "ende" if pruefung.aktiv else None
                pruefung = Bestaetigung(self.o.schwelle)
                pruefung.zuletzt = jetzt - self.o.nachlauf
            elif auftrag is None:
                was = pruefung.takt(jetzt)
            else:
                zeit, rgb, maske = auftrag
                hoehe, breite = rgb.shape[:2]
                if maske is not None and maske.any() and fehlschlaege % 2 == 0:
                    teil = ausschnitt(maske, breite, hoehe)
                else:
                    teil = (0, 0, breite, hoehe)
                sicherheit, kasten = self._personen.beste_person(rgb, teil)
                bewegt = bewegt_sich(maske, kasten, breite, hoehe)

                def gegenpruefung():
                    nonlocal wirklich
                    wirklich = self._personen.wirklich(rgb, kasten)
                    return wirklich

                was = pruefung.neu(zeit, sicherheit, bewegt, gegenpruefung)
                if was in ("nein", "treffer") and jetzt - notiert > 60:
                    notiert = jetzt
                    self.log.info("Verdacht auf eine Person (%.0f %%), Gegenprüfung %.0f %%", sicherheit * 100, wirklich * 100)
                # Ein Nein zählt als Fehlschlag, auch wenn sich das schnelle Modell sicher war
                treffer = was in ("start", "treffer") or (
                    was != "nein" and (sicherheit >= self.o.schwelle or pruefung.aktiv and pruefung.verdacht(sicherheit, bewegt)))
                fehlschlaege = 0 if treffer else fehlschlaege + 1
                if treffer and (was == "start" or sicherheit > self._bestes[0] + 0.05):
                    self._bestes = (sicherheit, self._jpeg(rgb))
                    if pruefung.aktiv:
                        self._melden(self.k.name, "bild", self._bestes[1])
            if was == "start":
                self._person_da = True
                ereignis = self._ereignis(wanduhr(pruefung.beginn))
                self._wunsch(pruefung.beginn - self.o.vorlauf, UNENDLICH, True)
                self.log.info("Person erkannt (Sicherheit %.0f %%)", wirklich * 100)
                self._melden(self.k.name, "new", (ereignis, ereignis))
            elif was == "ende":
                self._person_da = False
                self._person_weg(pruefung.zuletzt + self.o.nachlauf)
                vorher, ereignis = ereignis, {**ereignis, "end_time": time.time()}
                self._melden(self.k.name, "end", (vorher, ereignis))
            if not pruefung.aktiv and self._clip is None:
                self._bestes = (0.0, None)
            rest = ERKENNUNGSABSTAND - (time.monotonic() - jetzt)
            if auftrag is not None and rest > 0:
                time.sleep(rest)

    def _ereignis(self, beginn):
        """Gleicher Aufbau wie frigate/reviews, damit ein späterer Umstieg nur das Thema ändert."""
        kennung = f"{beginn:.3f}-{uuid.uuid4().hex[:6]}"
        return {
            "id": kennung, "camera": self.k.name, "start_time": beginn, "end_time": None, "severity": "alert",
            "data": {"detections": [kennung], "objects": ["person"], "sub_labels": [], "zones": [], "audio": []},
        }

    @staticmethod
    def _jpeg(rgb):
        puffer = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(rgb)).save(puffer, "JPEG", quality=85)
        return puffer.getvalue()
