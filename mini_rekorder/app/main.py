"""Mini-Rekorder: startet alles und gleicht alle paar Sekunden den Schalter „Kameras scharf“ ab."""
import logging
import os
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import optionen
import zuhause
from ablage import alles_loeschen, aufraeumen
from clip import reste_retten
from erkennung import Personenerkennung
from kamera import Kamera
from seite import INGRESS, Seite

ORDNER = os.environ.get("MR_ORDNER", "/media/mini-rekorder")
MERKER = os.environ.get("MR_MERKER", "/data/scharf")
log = logging.getLogger("rekorder")


def gemerkt():
    """Letzter bekannter Stand, falls Home Assistant beim Start noch nicht antwortet. Im Zweifel aus."""
    try:
        with open(MERKER) as f:
            return f.read() == "an"
    except OSError:
        return False


def arbeitsspeicher_mb(basis="/sys/fs/cgroup"):
    """Gleiche Rechnung wie die Anzeige der App in Home Assistant: ohne Dateien, die nur zwischengespeichert sind."""
    try:
        with open(f"{basis}/memory.current") as f:
            belegt = int(f.read())
        with open(f"{basis}/memory.stat") as f:
            return (belegt - next(int(z.split()[1]) for z in f if z.startswith("inactive_file "))) // 1024**2
    except OSError:
        with open("/proc/self/smaps_rollup") as f:
            return next(int(z.split()[1]) for z in f if z.startswith("Pss_Anon:")) // 1024


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", datefmt="%d.%m. %H:%M:%S")
    o = optionen.laden()
    os.makedirs(ORDNER, exist_ok=True)
    ende = threading.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: ende.set())
    reste_retten(ORDNER)

    fertigsteller = ThreadPoolExecutor(1)
    mqtt = None

    def melden(kamera, art, inhalt):
        if mqtt:
            mqtt.ereignis(kamera, art, inhalt)

    personen = Personenerkennung(os.environ.get("MR_MODELL", "/modell"))
    kameras = [Kamera(k, o, personen, melden, ORDNER, fertigsteller) for k in o.kameras]
    for k in kameras:
        k.starten()
    scharf = gemerkt()
    takt = [time.monotonic()]

    def gesund():
        return time.monotonic() - takt[0] < 60 and all(k.lebt for k in kameras)

    def stand():
        if not kameras:
            return "Noch keine Kamera eingerichtet. Bitte die Zugangsdaten in den Einstellungen der App eintragen."
        kaputt = [k.k.name.title() for k in kameras if k.gestoert]
        if kaputt:
            return "Kein Bild von: " + ", ".join(kaputt)
        return "Kameras sind scharf, Aufnahme bereit." if scharf else "Kameras sind nicht scharf, es wird nichts aufgenommen."

    erlaubt = INGRESS | set(filter(None, os.environ.get("MR_ERLAUBT", "").split(",")))
    Seite(ORDNER, [k.name for k in o.kameras], stand, gesund, erlaubt=erlaubt)
    log.info("Gestartet mit %d Kamera(s)", len(kameras))

    letzter_stand, naechstes_aufraeumen, naechster_speicher, stoerung = None, 0.0, 0.0, {}
    while not ende.is_set():
        jetzt = takt[0] = time.monotonic()
        if mqtt is None:
            try:
                mqtt = zuhause.Mqtt(o.kameras, lambda: log.info("%d Clips gelöscht", alles_loeschen(ORDNER, o.kameras)),
                                    lambda name: next(k for k in kameras if k.k.name == name).aufnehmen())
            except (OSError, KeyError, ValueError):
                log.warning("MQTT ist noch nicht erreichbar")
        gelesen = zuhause.schalter_lesen(o.scharf_schalter)
        scharf = scharf if gelesen is None else gelesen
        if scharf != letzter_stand:
            log.info("Kameras sind %s", "scharf" if scharf else "nicht scharf")
            for k in kameras:
                k.scharf(scharf)
            with open(MERKER, "w") as f:
                f.write("an" if scharf else "aus")
            letzter_stand = scharf
        if mqtt:
            for k in kameras:
                if stoerung.get(k.k.name) != k.gestoert:
                    stoerung[k.k.name] = k.gestoert
                    mqtt.senden(f"{zuhause.BASIS}/{k.k.name}/stoerung", "ON" if k.gestoert else "OFF", True)
            if jetzt >= naechster_speicher:
                naechster_speicher = jetzt + 300
                mqtt.senden(f"{zuhause.BASIS}/arbeitsspeicher", str(arbeitsspeicher_mb()), True)
        if jetzt >= naechstes_aufraeumen:
            naechstes_aufraeumen = jetzt + 1800
            try:
                aufraeumen(ORDNER, o.kameras, o.mindestens_frei_gb)
            except OSError:
                log.exception("Aufräumen fehlgeschlagen")
        ende.wait(3)

    log.info("Wird beendet")
    for k in kameras:
        k.scharf(False)
    for k in kameras:
        k.beenden()
    fertigsteller.shutdown()
    if mqtt:
        mqtt.beenden()


if __name__ == "__main__":
    main()
