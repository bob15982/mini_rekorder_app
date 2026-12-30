# Mini-Rekorder

Nimmt Kameras auf, solange ein Schalter („Kameras scharf“) an ist, und erkennt Personen. Kann neben Frigate laufen.

## Einrichten

1. Je Kamera einen Namen (nur Kleinbuchstaben, Ziffern, `_`), Adresse, Benutzer und Passwort des Kamera-Kontos eintragen
   (Tapo-App → Kamera → Einstellungen → Erweitert → Kamera-Konto).
2. App starten. Solange „Kameras scharf“ aus ist, besteht keine Verbindung zu den Kameras.
3. „Watchdog“ einschalten. Dann startet Home Assistant die App neu, falls sie hängt.

Kommen Frigate oder das Livebild ins Stocken, bei der Kamera „aufnahme“ und „erkennung“ beide auf `stream2` stellen.
Dann gibt es nur eine Verbindung je Kamera, aber kleinere Bilder (640×360).

## Aufnahmen

- Ansehen: „Weboberfläche öffnen“ oder Medien → Meine Medien → `mini-rekorder`.
- Je Kamera einstellbar: `person_tage` und `bewegung_tage` (0 = Bewegung ohne Person nicht speichern).
- Wird der Speicher knapp, löscht die App ihre ältesten eigenen Aufnahmen. Andere Dateien rührt sie nicht an.

## Für Automationen (MQTT)

| Thema | Inhalt |
|---|---|
| `minirekorder/status` | `online` / `offline` (auch nach einem Absturz) |
| `minirekorder/reviews` | wie `frigate/reviews`: `type` (`new`, `end`), `before`, `after` |
| `minirekorder/<kamera>/person` | `ON` / `OFF` |
| `minirekorder/<kamera>/bild` | Bild der letzten Person (JPEG) |
| `minirekorder/<kamera>/clip` | Datei des fertigen Clips |
| `minirekorder/<kamera>/stoerung` | `ON`, wenn trotz „scharf“ 45 s lang kein Bild kommt |
| `minirekorder/arbeitsspeicher` | Verbrauch in MB, alle 5 Minuten |
| `minirekorder/<kamera>/aufnehmen` | Nachricht `JETZT` speichert einen kurzen Clip, solange scharf ist. Er wird wie Bewegung aufbewahrt |
| `minirekorder/aufnahmen/loeschen` | Nachricht `ALLE` löscht alle Clips des Rekorders |

Die App legt damit ein eigenes Gerät „Mini-Rekorder“ an. Sie verschickt selbst keine Pushes.

## Modelle

- NanoDet-Plus-m 416 (Apache 2.0, siehe `modell/LICENSE-APACHE-2.0.txt`; RangiLyu/nanodet, bezogen über `nouman/nanodet-plus-onnx`)
- D-FINE-N (Apache 2.0; Peterande/D-FINE, bezogen über `onnx-community/dfine-nano-coco-ONNX`)
