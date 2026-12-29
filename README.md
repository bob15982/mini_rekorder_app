# Mini-Rekorder für Home Assistant

Kleiner, sparsamer Kamera-Rekorder mit Personenerkennung als Home-Assistant-App. Testversion, nur für amd64.

**Installieren:** Einstellungen → Apps → App-Store → ⋮ → Repositories → `https://github.com/bob15982/mini_rekorder_app`

Einrichtung: [DOCS.md](mini_rekorder/DOCS.md)

**Neue Version:** `version` in `mini_rekorder/config.yaml` erhöhen, `CHANGELOG.md` ergänzen, pushen. Home Assistant bietet dann das Update an.

**Tests:** Pakete aus `mini_rekorder/requirements.txt` und `pyyaml` installieren, dann `python3 -m unittest discover tests`.

Die mitgelieferten Erkennungsmodelle stehen unter der [Apache-Lizenz 2.0](mini_rekorder/modell/LICENSE-APACHE-2.0.txt), Herkunft siehe DOCS.md.
