# Änderungen

## 0.1.3

- Verbessert: Kleine, halb verdeckte oder fast stillstehende Personen werden jetzt erkannt, zum Beispiel Besuch hinter einer Glastür. Schon ein schwacher Verdacht wird genau gegengeprüft, zwei bestätigte Treffer lösen die Meldung aus.
- Neu: Ein Verdacht steht höchstens einmal pro Minute im Protokoll, auch wenn keine Meldung daraus wird.

## 0.1.2

- Behoben: Aufnahmen ruckelten bei Kameras mit springenden Zeitangaben. Alle Bilder werden jetzt gleichmäßig abgespielt.

## 0.1.1

- Neu: Aufnahme auf Wunsch, Nachricht `JETZT` an `minirekorder/<kamera>/aufnehmen`.
- Behoben: Fehlermeldung beim Beenden, wenn MQTT schon aus ist.

## 0.1.0

- Erste Testversion: Aufnahme mit Vorlauf, Personenerkennung, MQTT-Geräte, Clip-Liste.
