"""Einstellungen der App. Zugangsdaten werden nie ausgegeben."""
import json
import os
from dataclasses import dataclass, field
from urllib.parse import quote


@dataclass(frozen=True)
class KameraOptionen:
    name: str
    adresse: str
    benutzer: str = field(repr=False, default="")
    passwort: str = field(repr=False, default="")
    aufnahme: str = "stream1"
    erkennung: str = "stream2"  # gleich wie aufnahme = nur eine Verbindung zur Kamera
    person_tage: int = 10
    bewegung_tage: int = 0

    def url(self, strom):
        """Verbindungsadresse. Enthält das Passwort, darum niemals ins Protokoll schreiben."""
        ziel = self.adresse if ":" in self.adresse else f"{self.adresse}:554"
        konto = f"{quote(self.benutzer, safe='')}:{quote(self.passwort, safe='')}@" if self.benutzer else ""
        return f"rtsp://{konto}{ziel}/{strom}"


@dataclass(frozen=True)
class Optionen:
    kameras: tuple
    scharf_schalter: str = "input_boolean.kameras_scharf"
    vorlauf: int = 10
    nachlauf: int = 15
    schwelle: float = 0.5
    ton: bool = False
    mindestens_frei_gb: int = 10


def laden(pfad=None):
    pfad = pfad or os.environ.get("MR_OPTIONEN", "/data/options.json")
    with open(pfad, encoding="utf-8") as f:
        roh = json.load(f)
    # Kameras ohne Adresse sind noch nicht eingerichtet
    kameras = tuple(KameraOptionen(**k) for k in roh.pop("kameras", []) if k.get("adresse"))
    namen = [k.name for k in kameras]
    if len(set(namen)) != len(namen):
        raise ValueError("Zwei Kameras haben denselben Namen")
    return Optionen(kameras=kameras, **roh)
