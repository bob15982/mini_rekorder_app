"""Aufbewahrung. Fasst ausschließlich Dateien an, die der Rekorder selbst angelegt hat."""
import contextlib
import datetime as dt
import logging
import os
import re
import shutil

log = logging.getLogger("ablage")
TAG = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DATEI = re.compile(r"^\d{2}-\d{2}-\d{2}(-\d+)?_(person|bewegung)\.(mp4|jpg)$")


def aufnahmen(ordner, kamera):
    """(Tag, Dateiname, Art) aller eigenen Dateien, die ältesten zuerst."""
    basis = os.path.join(ordner, kamera)
    if not os.path.isdir(basis):
        return
    for tag in sorted(t for t in os.listdir(basis) if TAG.match(t)):
        for datei in sorted(os.listdir(os.path.join(basis, tag))):
            m = DATEI.match(datei)
            if m:
                yield tag, datei, m.group(2)


def _loeschen(ordner, kamera, tag, datei):
    with contextlib.suppress(FileNotFoundError):  # Aufräumen und „Alle löschen“ dürfen sich überschneiden
        os.remove(os.path.join(ordner, kamera, tag, datei))
    try:
        os.rmdir(os.path.join(ordner, kamera, tag))
    except OSError:
        pass  # noch nicht leer


def aufraeumen(ordner, kameras, mindestens_frei_gb, heute=None):
    heute = heute or dt.date.today()
    for k in kameras:
        tage = {"person": k.person_tage, "bewegung": k.bewegung_tage}
        for tag, datei, art in list(aufnahmen(ordner, k.name)):
            if (heute - dt.date.fromisoformat(tag)).days > tage[art]:
                _loeschen(ordner, k.name, tag, datei)
    alle = sorted((tag, datei, k.name) for k in kameras for tag, datei, _ in aufnahmen(ordner, k.name))
    geloescht = 0
    for tag, datei, name in alle:
        if shutil.disk_usage(ordner).free >= mindestens_frei_gb * 1024**3:
            break
        _loeschen(ordner, name, tag, datei)
        geloescht += 1
    if geloescht:
        log.warning("Speicherplatz knapp: %d älteste Dateien gelöscht", geloescht)


def alles_loeschen(ordner, kameras):
    n = 0
    try:
        for k in kameras:
            for tag, datei, _ in list(aufnahmen(ordner, k.name)):
                _loeschen(ordner, k.name, tag, datei)
                n += datei.endswith(".mp4")
    except OSError:
        log.exception("Löschen fehlgeschlagen")
    return n
