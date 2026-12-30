"""Verbindung zu Home Assistant (nur lesen) und MQTT."""
import contextlib
import json
import logging
import os
import urllib.error
import urllib.request

import paho.mqtt.client as mqtt

log = logging.getLogger("zuhause")
BASIS = "minirekorder"
STATUS = f"{BASIS}/status"
LOESCHEN = f"{BASIS}/aufnahmen/loeschen"


def _holen(pfad):
    adresse = os.environ.get("MR_SUPERVISOR", "http://supervisor") + pfad
    anfrage = urllib.request.Request(adresse, headers={"Authorization": f"Bearer {os.environ.get('SUPERVISOR_TOKEN', '')}"})
    with urllib.request.urlopen(anfrage, timeout=5) as antwort:
        return json.load(antwort)


def schalter_lesen(name):
    """True, False oder None, wenn Home Assistant gerade nicht antwortet."""
    try:
        return {"on": True, "off": False}.get(_holen(f"/core/api/states/{name}")["state"])
    except (urllib.error.URLError, OSError, ValueError, KeyError):
        return None


class Mqtt:
    def __init__(self, kameras, alles_loeschen, aufnehmen):
        self.kameras, self._alles_loeschen, self._aufnehmen = kameras, alles_loeschen, aufnehmen
        self.verbunden = False
        zugang = _holen("/services/mqtt")["data"]
        c = self._c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="mini-rekorder")
        if zugang.get("username"):
            c.username_pw_set(zugang["username"], zugang.get("password"))
        if zugang.get("ssl"):
            c.tls_set()
        c.will_set(STATUS, "offline", qos=1, retain=True)
        c.on_connect, c.on_disconnect, c.on_message = self._an, self._ab, self._nachricht
        c.reconnect_delay_set(1, 30)
        c.connect_async(zugang["host"], int(zugang["port"]), keepalive=30)
        c.loop_start()
        for k in kameras:  # nach einem Absturz könnte noch „Person da“ gespeichert sein
            self.senden(f"{BASIS}/{k.name}/person", "OFF", True)

    def _an(self, c, _u, _f, grund, _p):
        if grund.is_failure:
            log.warning("MQTT lehnt die Anmeldung ab: %s", grund)
            return
        self.verbunden = True
        self._anmelden()
        c.subscribe(LOESCHEN, qos=1)
        for k in self.kameras:
            c.subscribe(f"{BASIS}/{k.name}/aufnehmen", qos=1)
        self.senden(STATUS, "online", True)
        log.info("MQTT verbunden")

    def _ab(self, *_):
        self.verbunden = False

    def _nachricht(self, _c, _u, m):
        if m.topic == LOESCHEN and m.payload == b"ALLE" and not m.retain:
            self._alles_loeschen()
        for k in self.kameras:
            if m.topic == f"{BASIS}/{k.name}/aufnehmen" and m.payload == b"JETZT" and not m.retain:
                self._aufnehmen(k.name)

    def senden(self, thema, inhalt, behalten=False):
        if isinstance(inhalt, dict):
            inhalt = json.dumps(inhalt)
        self._c.publish(thema, inhalt, qos=1, retain=behalten)

    def ereignis(self, kamera, art, inhalt):
        if art in ("new", "end"):
            vorher, nachher = inhalt
            self.senden(f"{BASIS}/reviews", {"type": art, "before": vorher, "after": nachher})
            self.senden(f"{BASIS}/{kamera}/person", "ON" if art == "new" else "OFF", True)
        elif art == "bild":
            self.senden(f"{BASIS}/{kamera}/bild", inhalt, True)
        elif art == "clip":
            self.senden(f"{BASIS}/{kamera}/clip", inhalt)

    def beenden(self):
        with contextlib.suppress(RuntimeError, ValueError):  # MQTT ist schon weg, dann meldet der Broker „offline“ selbst
            self._c.publish(STATUS, "offline", qos=1, retain=True).wait_for_publish(3)
        self._c.disconnect()
        self._c.loop_stop()

    def _anmelden(self):
        """Legt in Home Assistant ein eigenes Gerät „Mini-Rekorder“ mit eigenen Entitäten an."""
        geraet = {"identifiers": ["mini_rekorder"], "name": "Mini-Rekorder", "manufacturer": "Eigenbau"}

        def neu(art, schluessel, name, **mehr):
            self.senden(f"homeassistant/{art}/mini_rekorder/{schluessel}/config", {
                "unique_id": f"mini_rekorder_{schluessel}", "default_entity_id": f"{art}.mini_rekorder_{schluessel}",
                "name": name, "availability_topic": STATUS, "device": geraet, **mehr}, True)

        for k in self.kameras:
            titel = k.name.replace("_", " ").title()
            neu("binary_sensor", f"{k.name}_person", f"{titel} Person", state_topic=f"{BASIS}/{k.name}/person", device_class="occupancy")
            neu("binary_sensor", f"{k.name}_stoerung", f"{titel} Störung", state_topic=f"{BASIS}/{k.name}/stoerung", device_class="problem")
            neu("image", f"{k.name}_person", f"{titel} letzte Person", image_topic=f"{BASIS}/{k.name}/bild", content_type="image/jpeg")
        neu("sensor", "arbeitsspeicher", "Arbeitsspeicher", state_topic=f"{BASIS}/arbeitsspeicher",
            unit_of_measurement="MB", device_class="data_size", state_class="measurement", entity_category="diagnostic")
