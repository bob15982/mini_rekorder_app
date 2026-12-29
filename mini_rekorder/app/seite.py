"""Kleine Seite in Home Assistant (Ingress) zum Ansehen der Clips. Zeigt nur an, ändert nichts."""
import html
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

from ablage import DATEI, TAG, aufnahmen

INGRESS = {"172.30.32.2"}
KOPF = """<!doctype html><html lang="de"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Mini-Rekorder</title><style>
:root{color-scheme:light dark}body{font:16px system-ui;margin:0 auto;max-width:900px;padding:16px}
nav a{margin-right:12px}h2{font-size:1.05rem;margin:24px 0 8px}
.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:12px}
.g a{color:inherit;text-decoration:none;border:1px solid #8886;border-radius:12px;overflow:hidden}
.g img,.g i{display:block;width:100%;aspect-ratio:16/9;object-fit:cover;background:#8883}
.g span{display:block;padding:8px 10px}video{width:100%;border-radius:12px}
</style>"""


def uebersicht(ordner, kameras, stand):
    teile = [KOPF, "<h1>Mini-Rekorder</h1><p>", html.escape(stand), "</p>"]
    tage = {}
    for k in kameras:
        for tag, datei, art in aufnahmen(ordner, k):
            if datei.endswith(".mp4"):
                tage.setdefault(tag, []).append((datei, k, art))
    for tag in sorted(tage, reverse=True):
        j, m, t = tag.split("-")
        teile.append(f"<h2>{t}.{m}.{j}</h2><div class=g>")
        for datei, k, art in sorted(tage[tag], reverse=True):
            pfad = f"{k}/{tag}/{datei}"
            jpg = pfad[:-4] + ".jpg"
            bild = f'<img loading=lazy alt="" src="datei/{jpg}">' if os.path.exists(os.path.join(ordner, jpg)) else "<i></i>"
            teile.append(f'<a href="clip/{pfad}">{bild}<span>{datei[:5].replace("-", ":")} Uhr · {k.title()} · {art.title()}</span></a>')
        teile.append("</div>")
    if not tage:
        teile.append("<p>Noch keine Aufnahmen.</p>")
    return "".join(teile)


class Seite(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, ordner, kameras, stand, gesund, port=8099, erlaubt=INGRESS):
        self.ordner, self.kameras, self.stand, self.gesund, self.erlaubt = ordner, kameras, stand, gesund, erlaubt
        super().__init__(("", port), _Anfrage)
        threading.Thread(target=self.serve_forever, daemon=True, name="seite").start()


class _Anfrage(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *_):
        pass

    def _text(self, code, text):
        daten = text.encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(daten)))
        self.end_headers()
        self.wfile.write(daten)

    def do_GET(self):
        s, pfad = self.server, unquote(self.path.split("?")[0])
        if pfad == "/gesund":
            return self._text(*((200, "ok") if s.gesund() else (503, "gestört")))
        if self.client_address[0] not in s.erlaubt:
            return self._text(403, "Nur über Home Assistant erreichbar")
        if pfad == "/":
            return self._text(200, uebersicht(s.ordner, s.kameras, s.stand()))
        teile = pfad.strip("/").split("/")
        if len(teile) == 4 and teile[1] in s.kameras and TAG.match(teile[2]) and DATEI.match(teile[3]):
            datei = os.path.join(s.ordner, *teile[1:])
            if os.path.isfile(datei):
                if teile[0] == "datei":
                    return self._datei(datei)
                if teile[0] == "clip":
                    hoch = "../" * 3
                    return self._text(200, f'{KOPF}<nav><a href="{hoch}">Zurück</a></nav><h2>{teile[1].title()}, {teile[3][:5].replace("-", ":")} Uhr</h2>'
                                           f'<video controls autoplay muted playsinline src="{hoch}datei/{"/".join(teile[1:])}"></video>')
        self._text(404, "Nicht gefunden")

    def _datei(self, pfad):
        groesse = os.path.getsize(pfad)
        von, bis, code = 0, groesse - 1, 200
        m = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range", ""))
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                von = int(m.group(1))
                bis = min(int(m.group(2) or bis), bis)
            else:
                von = max(0, groesse - int(m.group(2)))
            code = 206
            if von > bis:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{groesse}")
                self.send_header("Content-Length", "0")
                return self.end_headers()
        self.send_response(code)
        self.send_header("Content-Type", "video/mp4" if pfad.endswith(".mp4") else "image/jpeg")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(bis - von + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {von}-{bis}/{groesse}")
        self.end_headers()
        with open(pfad, "rb") as f:
            f.seek(von)
            rest = bis - von + 1
            try:
                while rest > 0 and (stueck := f.read(min(65536, rest))):
                    self.wfile.write(stueck)
                    rest -= len(stueck)
            except OSError:
                pass  # Wiedergabe wurde abgebrochen
