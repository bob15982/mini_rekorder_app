"""Tests für den Mini-Rekorder, ohne Kameras und ohne Verbindung nach Hause.

Aufruf:  python3 -m unittest discover tests
Braucht die Pakete aus mini_rekorder/requirements.txt.
"""
import datetime as dt
import json
import logging
import os
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import av
import numpy as np

APP = Path(__file__).resolve().parents[1] / "mini_rekorder"
sys.path.insert(0, str(APP / "app"))

import ablage  # noqa: E402
import kamera  # noqa: E402
import optionen  # noqa: E402
import zuhause  # noqa: E402
from clip import Clip, Paket, Vorlauf, glaetten, reste_retten  # noqa: E402
from erkennung import Bestaetigung, Bewegung, Personenerkennung, ausschnitt, bewegt_sich  # noqa: E402
from optionen import KameraOptionen, Optionen  # noqa: E402
from seite import Seite  # noqa: E402

logging.disable(logging.CRITICAL)
VORNE = KameraOptionen("vorne", "kamera.test", "nutzer", "ge/heim@#1", person_tage=10, bewegung_tage=0)
HINTEN = KameraOptionen("hinten", "kamera.test", person_tage=10, bewegung_tage=2)


def testvideo(pfad, sekunden=6):
    """Kleines H.264-Video mit einem Vollbild pro Sekunde."""
    with av.open(str(pfad), "w", format="matroska") as aus:
        s = aus.add_stream("libx264", rate=10, options={"sc_threshold": "0"})
        c = s.codec_context
        c.width, c.height, c.pix_fmt, c.gop_size, c.max_b_frames = 64, 64, "yuv420p", 10, 0
        for i in range(sekunden * 10):
            aus.mux(s.encode(av.VideoFrame.from_ndarray(np.full((64, 64, 3), i, np.uint8), "rgb24")))
        aus.mux(s.encode(None))


def pakete(quelle):
    v = quelle.streams.video[0]
    for p in quelle.demux(v):
        if p.dts is not None:
            yield Paket(float(p.pts * v.time_base), bytes(p), p.pts, p.dts, p.duration, p.is_keyframe, True)


class Ordner(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.ordner = t.name

    def datei(self, kam, tag, name, inhalt=b"x"):
        p = Path(self.ordner, kam, str(tag), name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(inhalt)
        return p


class TestOptionen(Ordner):
    def test_passwort_erscheint_nie_in_ausgaben(self):
        self.assertNotIn("ge/heim", repr(VORNE) + str(Optionen((VORNE,))))
        self.assertEqual(VORNE.url("stream1"), "rtsp://nutzer:ge%2Fheim%40%231@kamera.test:554/stream1")

    def test_standard_aus_config_passt_und_leere_kameras_fallen_weg(self):
        import yaml
        roh = yaml.safe_load((APP / "config.yaml").read_text())
        self.assertEqual(set(roh["options"]), set(roh["schema"]))
        pfad = Path(self.ordner, "o.json")
        leer = {"adresse": "", "benutzer": "", "passwort": "", "aufnahme": "stream1", "erkennung": "stream2",
                "person_tage": 10, "bewegung_tage": 0}
        self.assertEqual(set(leer) | {"name"}, set(roh["schema"]["kameras"][0]))
        roh["options"]["kameras"] = [{"name": "vorne", **leer, "adresse": "kamera.test"}, {"name": "hinten", **leer}]
        pfad.write_text(json.dumps(roh["options"]))
        o = optionen.laden(pfad)
        self.assertEqual([k.name for k in o.kameras], ["vorne"])
        self.assertEqual((o.vorlauf, o.nachlauf, o.kameras[0].person_tage), (10, 15, 10))


class TestBestaetigung(unittest.TestCase):
    def setUp(self):
        self.b = Bestaetigung()
        self.geprueft = 0

    def neu(self, zeit, sicherheit, bewegt=True, wirklich=0.8):
        def gegenpruefung():
            self.geprueft += 1
            return wirklich
        return self.b.neu(zeit, sicherheit, bewegt, gegenpruefung)

    def test_zwei_treffer_starten_und_pause_beendet(self):
        self.assertEqual([self.neu(t, 0.7) for t in (1, 1.5)], ["treffer", "start"])
        self.assertEqual(self.b.beginn, 1)
        self.assertIsNone(self.neu(11, 0.1))
        self.assertEqual(self.b.takt(12.1), "ende")

    def test_einzelne_treffer_melden_nichts(self):
        self.assertNotIn("start", [self.neu(t, 0.9) for t in (0, 5, 10, 15)])

    def test_schwacher_verdacht_reicht_wenn_die_gegenpruefung_zustimmt(self):
        # Halb verdeckte Person: dazwischen ging jedes zweite Bild an eine Figur neben der Tür
        folge = [(0, 0.46, True), (0.4, 0.24, False), (0.8, 0.42, True)]
        self.assertEqual([self.neu(*f) for f in folge], ["treffer", None, "start"])

    def test_gegenpruefung_sagt_nein(self):
        self.assertNotIn("start", [self.neu(t * 0.4, 0.9, wirklich=0.4) for t in range(50)])
        self.assertLess(self.geprueft, 20)  # nicht bei jedem Bild, das kostet zu viel Rechenzeit
        self.assertEqual([self.neu(t, 0.8) for t in (30, 31)], ["treffer", "start"])

    def test_ohne_bewegung_oder_verdacht_keine_gegenpruefung(self):
        for t in range(20):
            self.neu(t / 2, 0.9, bewegt=False)
            self.neu(t / 2, 0.25)
        self.assertEqual(self.geprueft, 0)

    def test_stillstehende_person_haelt_das_ereignis_offen(self):
        for t in (0, 1):
            self.neu(t, 0.8)
        self.assertFalse(any(self.neu(t, 0.8, False) for t in range(2, 60)))

    def test_figur_neben_der_tuer_haelt_nichts_offen(self):
        for t in (0, 1):
            self.neu(t, 0.8)
        self.assertIn("ende", [self.neu(t, 0.33, False) for t in range(2, 20)])


class TestBewegung(unittest.TestCase):
    def setUp(self):
        self.leer = np.full((90, 160), 100, np.uint8)
        self.b = Bewegung()
        self.b.pruefen(self.leer)

    def test_ruhe_und_uhrzeit_im_bild_zaehlen_nicht(self):
        self.assertIsNone(self.b.pruefen(self.leer))
        uhr = self.leer.copy()
        uhr[2:5, 2:14] = 255
        self.assertIsNone(self.b.pruefen(uhr))

    def test_bewegung_mit_ort(self):
        bild = self.leer.copy()
        bild[40:70, 20:32] = 200
        m = self.b.pruefen(bild)
        x0, y0, x1, y1 = ausschnitt(m, 640, 360)
        self.assertTrue(x0 <= 80 and x1 >= 128 and y0 <= 160 and y1 >= 280)
        self.assertEqual(x1 - x0, y1 - y0)
        self.assertTrue(bewegt_sich(m, (80, 160, 128, 280), 640, 360))
        self.assertFalse(bewegt_sich(m, (400, 100, 500, 300), 640, 360))

    def test_licht_an_prueft_das_ganze_bild(self):
        m = self.b.pruefen(np.full((90, 160), 220, np.uint8))
        self.assertIsNotNone(m)
        self.assertEqual(ausschnitt(m, 640, 360), (0, 0, 640, 360))
        self.assertIsNone(self.b.pruefen(np.full((90, 160), 220, np.uint8)))


class TestModell(unittest.TestCase):
    def test_leere_bilder_enthalten_keine_person(self):
        p = Personenerkennung(str(APP / "modell"))
        for wert in (0, 114, 255):
            s, (x0, y0, x1, y1) = p.beste_person(np.full((360, 640, 3), wert, np.uint8), (0, 0, 640, 360))
            self.assertLess(s, 0.3)
            self.assertLess(p.wirklich(np.full((360, 640, 3), wert, np.uint8), (300, 100, 360, 300)), 0.3)
            self.assertTrue(0 <= x0 <= x1 <= 640 and 0 <= y0 <= y1 <= 360)


class TestClip(Ordner):
    def setUp(self):
        super().setUp()
        self.video = Path(self.ordner, "quelle.mkv")
        testvideo(self.video)

    def test_vorlauf_beginnt_mit_vollbild_und_bleibt_klein(self):
        v = Vorlauf(2)
        with av.open(str(self.video)) as q:
            for p in pakete(q):
                v.dazu(p)
        liste = v.ab(3.5)
        self.assertTrue(liste[0].schluessel)
        self.assertAlmostEqual(liste[0].zeit, 3.0, places=1)
        self.assertAlmostEqual(v.ab(0)[0].zeit, 3.0, places=1)
        self.assertEqual(v.bytes, sum(len(p.daten) for p in v.ab(0)))

    def clip(self, ende=None, person=False):
        with av.open(str(self.video)) as q:
            c = Clip(os.path.join(self.ordner, "vorne"), time.time(), q.streams.video[0])
            for p in pakete(q):
                c.schreiben(p)
            if person:
                c.als_person()
            if ende:
                return c.schliessen()
            c._aus.close()

    def test_clip_ist_vollstaendig_abspielbar(self):
        pfad = self.clip(ende=True, person=True)
        self.assertTrue(pfad.endswith("_person.mp4"))
        with av.open(pfad) as c:
            self.assertEqual(sum(1 for _ in c.decode(video=0)), 60)
        self.assertEqual(len(os.listdir(os.path.dirname(pfad))), 1)

    def test_springende_kamerazeiten_werden_fluessig(self):
        """So kommen die Zeiten von echten Kameras: ein Drittel der Bilder zugleich, dann fast eine halbe Sekunde Pause."""
        with av.open(str(self.video)) as q:
            strom = q.streams.video[0]
            je_bild = round(1 / 15 / strom.time_base)
            c = Clip(os.path.join(self.ordner, "vorne"), time.time(), strom)
            for i, p in enumerate(pakete(q)):
                zeit = (i + 6 if i % 15 < 8 else i) * je_bild
                c.schreiben(p._replace(pts=zeit, dts=zeit))
            pfad = c.schliessen()
        with av.open(pfad) as c:
            zeiten = [float(b.pts * b.time_base) for b in c.decode(video=0)]
        self.assertEqual(len(zeiten), 60)
        abstaende = np.diff(zeiten)
        self.assertGreater(abstaende.min(), 0.04)
        self.assertLess(abstaende.max(), 0.1)

    def test_echte_aussetzer_bleiben_pausen(self):
        zeiten = np.concatenate([np.arange(60) / 15, 10 + np.arange(60) / 15])
        neu = np.diff(glaetten(zeiten))
        self.assertAlmostEqual(neu[59], zeiten[60] - zeiten[59], places=2)
        self.assertAlmostEqual(np.delete(neu, 59).max(), 1 / 15, places=3)

    def test_zwei_clips_in_derselben_sekunde(self):
        with mock.patch("time.time", return_value=1.8e9):
            a, b = self.clip(ende=True), self.clip(ende=True)
        self.assertNotEqual(a, b)
        self.assertEqual(len(list(ablage.aufnahmen(self.ordner, "vorne"))), 2)

    def test_nach_stromausfall_wird_gerettet(self):
        self.clip(person=True)
        tag = next(Path(self.ordner, "vorne").iterdir())
        teil = next(tag.iterdir())
        teil.write_bytes(teil.read_bytes()[:-300])
        Path(tag, "01-01-01_person.teil").write_bytes(b"kaputt")
        reste_retten(self.ordner)
        [fertig] = tag.iterdir()
        self.assertTrue(fertig.name.endswith("_person.mp4"))
        with av.open(str(fertig)) as c:
            self.assertGreater(sum(1 for _ in c.decode(video=0)), 30)


class TestAblage(Ordner):
    heute = dt.date(2026, 12, 29)

    def namen(self):
        return sorted(str(p.relative_to(self.ordner)) for p in Path(self.ordner).rglob("*") if p.is_file())

    def tag(self, n):
        return self.heute - dt.timedelta(days=n)

    def test_aufbewahrung(self):
        for kam in ("vorne", "hinten"):
            for n in (0, 1, 2, 3, 10, 11):
                self.datei(kam, self.tag(n), "10-00-00_person.mp4")
                self.datei(kam, self.tag(n), "11-00-00_bewegung.mp4")
        fremd = [self.datei("vorne", self.tag(99), "urlaub.mp4"), self.datei("vorne", "Fotos", "10-00-00_person.mp4"),
                 self.datei("frigate", self.tag(99), "10-00-00_person.mp4")]
        ablage.aufraeumen(self.ordner, (VORNE, HINTEN), 0, self.heute)
        uebrig = {k: [(self.heute - dt.date.fromisoformat(t)).days for t, _, a in ablage.aufnahmen(self.ordner, k) if a == art]
                  for k, art in (("vorne", "person"), ("hinten", "bewegung"))}
        self.assertEqual(uebrig, {"vorne": [10, 3, 2, 1, 0], "hinten": [2, 1, 0]})
        self.assertEqual([a for *_, a in ablage.aufnahmen(self.ordner, "vorne")].count("bewegung"), 1)
        self.assertTrue(all(f.exists() for f in fremd))

    def test_platz_knapp_loescht_das_aelteste_zuerst(self):
        for n in (1, 2, 3):
            self.datei("vorne", self.tag(n), "10-00-00_person.mp4")
        frei = iter([0, 0, 99 * 1024**3])
        with mock.patch("shutil.disk_usage", side_effect=lambda _: mock.Mock(free=next(frei))):
            ablage.aufraeumen(self.ordner, (VORNE,), 10, self.heute)
        self.assertEqual(self.namen(), [f"vorne/{self.tag(1)}/10-00-00_person.mp4"])

    def test_alles_loeschen_laesst_fremdes_stehen(self):
        self.datei("vorne", self.tag(1), "10-00-00_person.mp4")
        self.datei("vorne", self.tag(1), "10-00-00_person.jpg")
        self.datei("vorne", self.tag(1), "notiz.txt")
        self.assertEqual(ablage.alles_loeschen(self.ordner, (VORNE,)), 1)
        self.assertEqual(self.namen(), [f"vorne/{self.tag(1)}/notiz.txt"])


class TestSeite(Ordner):
    def setUp(self):
        super().setUp()
        self.datei("vorne", "2026-12-29", "10-00-00_person.mp4", bytes(range(100)))
        self.datei("vorne", "2026-12-29", "geheim.txt")
        self.gesund = True
        self.s = Seite(self.ordner, ["vorne"], lambda: "Bereit", lambda: self.gesund, port=0, erlaubt={"127.0.0.1"})
        self.addCleanup(self.s.server_close)
        self.addCleanup(self.s.shutdown)

    def hole(self, pfad, **kopf):
        r = urllib.request.Request(f"http://127.0.0.1:{self.s.server_address[1]}{pfad}", headers=kopf)
        try:
            with urllib.request.urlopen(r) as a:
                return a.status, a.read()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read()

    def test_uebersicht_clip_und_teilabruf(self):
        self.assertIn(b"10:00 Uhr", self.hole("/")[1])
        self.assertEqual(self.hole("/clip/vorne/2026-12-29/10-00-00_person.mp4")[0], 200)
        d = "/datei/vorne/2026-12-29/10-00-00_person.mp4"
        self.assertEqual(self.hole(d), (200, bytes(range(100))))
        self.assertEqual(self.hole(d, Range="bytes=10-19"), (206, bytes(range(10, 20))))
        self.assertEqual(self.hole(d, Range="bytes=-5"), (206, bytes(range(95, 100))))
        self.assertEqual(self.hole(d, Range="bytes=100-")[0], 416)

    def test_nur_eigene_dateien(self):
        for p in ("/datei/vorne/2026-12-29/geheim.txt", "/datei/../../etc/passwd", "/datei/vorne/%2e%2e/%2e%2e",
                  "/datei/hinten/2026-12-29/10-00-00_person.mp4"):
            self.assertEqual(self.hole(p)[0], 404, p)

    def test_zugriff_nur_ueber_home_assistant(self):
        self.s.erlaubt = {"172.30.32.2"}
        self.assertEqual(self.hole("/")[0], 403)
        self.assertEqual(self.hole("/gesund")[0], 200)
        self.gesund = False
        self.assertEqual(self.hole("/gesund")[0], 503)


class TestKamera(Ordner):
    def neu(self, k=HINTEN):
        self.meldungen = []
        return kamera.Kamera(k, Optionen((k,)), None, lambda *a: self.meldungen.append(a), self.ordner, None)

    def test_person_haelt_offen_bewegung_verkuerzt_nicht(self):
        k = self.neu()
        k._wunsch(0, 25, False)
        k._wunsch(2, kamera.UNENDLICH, True)
        k._wunsch(5, 30, False)
        self.assertEqual((k._ab, k._bis, k._person), (0, kamera.UNENDLICH, True))
        k._person_weg(50)
        self.assertEqual((k._bis, k._person), (50, False))

    def test_passwort_nicht_im_protokoll(self):
        k = self.neu(KameraOptionen("vorne", "127.0.0.1:9", "nutzer", "supergeheim"))
        logging.disable(logging.NOTSET)
        self.addCleanup(logging.disable, logging.CRITICAL)
        with self.assertLogs("vorne") as protokoll:
            k.starten()
            k.scharf(True)
            time.sleep(1.5)
            k.beenden()
        self.assertNotIn("supergeheim", "\n".join(protokoll.output))

    def test_beim_beenden_keine_neue_verbindung(self):
        k = self.neu()
        with mock.patch.object(k, "_strom_lesen") as lesen:
            k.starten()
            k.beenden()
        lesen.assert_not_called()
        self.assertFalse(any(t.is_alive() for t in k._threads))

    def test_unscharf_ist_keine_stoerung(self):
        k = self.neu()
        k._stroeme = ["stream1"]
        self.assertFalse(k.gestoert)
        k.scharf(True)
        self.assertFalse(k.gestoert)
        k._scharf_seit -= 46
        self.assertTrue(k.gestoert)

    def test_aufnahme_auf_wunsch(self):
        video = Path(self.ordner, "quelle.mkv")
        testvideo(video)
        k = self.neu()
        k._fertigsteller = ThreadPoolExecutor(1)
        k.aufnehmen()  # nicht scharf
        self.assertIsNone(k._bis)
        k.scharf(True)
        k.aufnehmen()
        with mock.patch.object(KameraOptionen, "url", return_value=str(video)):
            k._strom_lesen("stream1", True, False)
        k._clip_zu()
        k._fertigsteller.shutdown()
        (kam, art, inhalt), = self.meldungen
        self.assertEqual((kam, art, inhalt["person"]), ("hinten", "clip", False))
        with av.open(inhalt["datei"]) as c:
            self.assertEqual(sum(1 for _ in c.decode(video=0)), 60)

    def test_wunsch_kommt_nur_mit_der_richtigen_nachricht_an(self):
        m = zuhause.Mqtt.__new__(zuhause.Mqtt)
        m.kameras, m._alles_loeschen, m._aufnehmen = (VORNE, HINTEN), mock.Mock(), mock.Mock()
        for thema, inhalt, alt in (("hinten/aufnehmen", b"JETZT", False), ("hinten/aufnehmen", b"JETZT", True),
                                   ("vorne/aufnehmen", b"x", False), ("aufnahmen/loeschen", b"JETZT", False)):
            m._nachricht(None, None, mock.Mock(topic=f"minirekorder/{thema}", payload=inhalt, retain=alt))
        m._aufnehmen.assert_called_once_with("hinten")
        m._alles_loeschen.assert_not_called()

    def test_meldung_passt_zu_den_bedingungen_der_automationen(self):
        e = self.neu()._ereignis(1.8e9)
        # so prüfen die heutigen Automationen frigate/reviews
        self.assertEqual((e["camera"], e["severity"]), ("hinten", "alert"))
        self.assertIn("person", e["data"]["objects"])
        self.assertTrue(e["data"]["detections"][0])


class TestArbeitsspeicher(Ordner):
    def test_zwischengespeicherte_dateien_zaehlen_nicht(self):
        import main
        Path(self.ordner, "memory.current").write_text(str(300 * 1024**2))
        Path(self.ordner, "memory.stat").write_text(f"anon 5\ninactive_file {180 * 1024**2}\n")
        self.assertEqual(main.arbeitsspeicher_mb(self.ordner), 120)
        self.assertGreater(main.arbeitsspeicher_mb("/gibt/es/nicht"), 5)


class TestHomeAssistant(unittest.TestCase):
    def test_antwortet_ha_nicht_bleibt_der_stand_unbekannt(self):
        with mock.patch.object(zuhause, "_holen", side_effect=urllib.error.URLError("weg")):
            self.assertIsNone(zuhause.schalter_lesen("input_boolean.x"))
        for zustand, soll in (("on", True), ("off", False), ("unavailable", None)):
            with mock.patch.object(zuhause, "_holen", return_value={"state": zustand}):
                self.assertIs(zuhause.schalter_lesen("input_boolean.x"), soll)

    def test_beenden_ohne_mqtt(self):
        m = zuhause.Mqtt.__new__(zuhause.Mqtt)
        m._c = zuhause.mqtt.Client(zuhause.mqtt.CallbackAPIVersion.VERSION2)
        m.beenden()

    def test_nur_eigene_themen(self):
        for thema in (zuhause.BASIS, zuhause.STATUS, zuhause.LOESCHEN):
            self.assertFalse(thema.startswith("frigate"))


if __name__ == "__main__":
    unittest.main()
