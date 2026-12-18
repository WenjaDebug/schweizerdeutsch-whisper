# Gschribe: App und Diktat starten

Alles liegt auf deinem Mac in `~/schweizerdeutsch-whisper/app/`. Starte jedes Mal so:

```bash
cd ~/schweizerdeutsch-whisper
source .venv/bin/activate
```

## Neu am 2.12.: unsichere Wörter und «Korrektur lernen»

- **Unsichere Wörter** sind im Text leicht gewellt unterstrichen. Dort war sich das Modell unter 50 % sicher. So siehst
  du sofort, wo du nachschauen solltest. Abschalten: `--markieren aus`.
- **Korrektur lernen:** Klick in den Text und verbessere ein falsches Wort. Dann erscheint der Knopf
  «Korrektur lernen». Er speichert die Aufnahme und deinen richtigen Text in `data/korrekturen/` (gleiches Format
  wie die Aufnahme-App, nur Aufnahmen bis 30 Sekunden). So sammelt sich im Alltag Trainingsmaterial für den nächsten
  Lauf, ohne extra Aufnahme-Sessions. Abschalten: `--sammeln aus`.
- Beides gibt es nur lokal. Auf der Hugging-Face-Version ist es aus (dort werden keine Aufnahmen gespeichert).

## Das ist neu (Stand 1.12.)

Das Modell ist jetzt standardmässig **Lauf 5**. `--model` braucht es nicht mehr:

```bash
python app/server.py            # Computer: http://localhost:7860
python app/server.py --handy    # Handy im gleichen WLAN
```

- **Live-Text:** Während du redest, erscheint der Text grau. Nach jeder kurzen Pause wird der Satz nochmals sorgfältig
  abgeschrieben und schwarz. Nach dem Stopp fehlt nur noch der letzte Satz, deshalb ist der Text fast sofort fertig.
  (Im Terminal steht beim Start «Live-Text während der Aufnahme: an». Abschalten: `--live aus`.)
- **Beam Search:** Das Modell prüft mehrere ganze Sätze und nimmt den besten. Das gibt bessere Grammatik und ist
  etwas langsamer. Zum Vergleichen: `--beam 1` (alter Schnellmodus).
- **Wortliste** `app/wortliste.tsv`: 828 feste Korrekturen, die meisten aus deiner Liste (Hoi → Hallo, poschte →
  einkaufen, Resti → Restaurant, Büsi → Katze ...). Im Terminal steht «Wortliste: 828 Korrekturen». Selbst
  ergänzen: Datei in TextEdit öffnen, Zeile `was das Modell schreibt<Tab>was stehen soll`, Server neu starten.
  Zum Vergleichen ohne Liste: `--keine-wortliste`.
- Das Diktat (`python app/diktat.py`) benutzt automatisch Lauf 5, Beam Search und die Wortliste.

**Bitte testen:** den Timon-Satz von heute Morgen nochmals, dann 2 bis 3 eigene Sätze mit Alltagswörtern.
Was falsch ist, schickst du mir als Screenshot.

**Danach Lauf 6:** Anleitung in `schritt12/ANLEITUNG_LAUF6.md` (300 neue Sätze mit 60 Alltagswörtern aufnehmen,
dann Training über Nacht).

---

## 1. Web-App auf dem Computer (2 min)

```bash
python app/server.py
```

Dann im Browser **http://localhost:7860** öffnen.

- **Was passiert:** `server.py` lädt das schnelle Modell Lauf 5 (`models/large-v3-lauf5-ct2-int8`, auf dem Mac über MPS) und liefert die Seite aus `app/static/` aus. Die Seite nimmt im Browser auf, wandelt die
  Aufnahme in 16-kHz-WAV um, schickt sie an den Server und zeigt die Sätze, sobald sie fertig sind.
- Ausprobieren: grosser roter Knopf (oder Leertaste), eine Datei auf die Seite ziehen, die drei Beispiele,
  Kopieren, Teilen, Speichern, oben rechts hell/dunkel.
- Beenden: `Ctrl+C` im Terminal.
- Nur das Design ansehen, ohne Modell: `python app/server.py --model demo`

## 2. Web-App auf dem Handy (5 min)

Handy und Mac im **gleichen WLAN**, dann:

```bash
python app/server.py --handy
```

- Im Terminal steht eine Adresse wie `https://192.168.1.23:7860`. Die auf dem Handy öffnen.
- Das Handy warnt «nicht sicher» oder «nicht privat». Das liegt am selbst erstellten Zertifikat und ist hier
  in Ordnung: auf «Details» → «Diese Website besuchen» (iPhone) bzw. «Erweitert» → «Weiter» (Android).
- **Warum HTTPS?** Handys erlauben das Mikrofon nur auf sicheren Seiten. Ohne `--handy` geht auf dem Handy
  nur «Datei hochladen».
- Tipp: In Safari «Teilen» → «Zum Home-Bildschirm». Dann sieht Gschribe aus wie eine echte App.
- Wenn der Mac fragt, ob Python eingehende Verbindungen annehmen darf: **Erlauben**.

## 3. Diktieren in Word und überall (10 min beim ersten Mal)

Einmalig die zusätzlichen Pakete installieren:

```bash
pip install -r app/requirements_diktat.txt
```

Dann starten:

```bash
python app/diktat.py
```

- **Bedienung:** Word öffnen, Cursor setzen. **Rechte Option-Taste (⌥) gedrückt halten**, Schweizerdeutsch
  reden, loslassen. Nach 1 bis 3 Sekunden erscheint der hochdeutsche Text an der Cursor-Stelle.
- Beim ersten Start fragt der Mac nach Berechtigungen. Falls nichts passiert: **Systemeinstellungen →
  Datenschutz & Sicherheit** und dort bei **Mikrofon**, **Bedienungshilfen** und **Eingabeüberwachung**
  jeweils **Terminal** einschalten. Danach Terminal ganz beenden (Cmd+Q) und neu starten.
- **Was passiert:** Solange die Taste gedrückt ist, nimmt das Programm auf. Beim Loslassen schreibt das
  Modell ab, legt den Text kurz in die Zwischenablage und drückt für dich Cmd+V. Danach kommt deine alte
  Zwischenablage zurück.
- Andere Taste: `--taste f8`. Ohne Halten (einmal drücken = Start, nochmals = Stopp): `--modus umschalten`.
- Wenn du die rechte Option-Taste zusammen mit einer anderen Taste drückst (z.B. ⌥+G für @), merkt das
  Programm das und verwirft die Aufnahme.
- Das Mikrofon bleibt offen, solange das Programm läuft (oranger Punkt oben rechts), damit der Anfang
  des ersten Worts nicht fehlt. Aufgenommen wird nur, solange du die Taste hältst.
- Testen ohne Tasten: `python app/diktat.py --probe app/examples/bern.flac`

## 4. Neues Modell einsetzen (z.B. Lauf 6)

Die App selbst bleibt gleich. Nur drei Dinge ändern sich:

1. **Modell schnell machen** (wie bei Lauf 3):
   ```bash
   python schritt7/convert_ct2.py --model models/large-v3-lauf6/best --out models/large-v3-lauf6-ct2-int8
   ```
2. **App mit dem neuen Modell starten:**
   ```bash
   python app/server.py --model models/large-v3-lauf6-ct2-int8
   ```
3. **Zahlen auf der Seite aktualisieren** (Grafik pro Kanton und Gesamtwert), mit der Ergebnis-CSV vom Pod:
   ```bash
   pip install jiwer   # falls noch nicht da
   python app/update_stats.py --modell results/dialekt_large-v3-lauf6_best_test.csv --version "Lauf 6, Dezember 2026"
   ```
   Den Berner-Grossrat-Wert (zweiter Eintrag unter `ergebnisse`) und die Zeilen unter `fakten` in
   `app/app_config.json` von Hand anpassen. Server neu starten.

## 5. Auf Hugging Face veröffentlichen

Die Space-Version liegt nach `python veroeffentlichung/release/build_release.py --projekt .` in
`veroeffentlichung/release/out/space/`. Sie läuft als **Gradio-Space auf ZeroGPU** (geteilte GPU von
Hugging Face, für Gratiskonten verfügbar) und lädt das Hauptmodell von Hugging Face. Die Seite ist dieselbe
wie lokal; `space/app.py` hängt nur die GPU-Rechnung ein.

```bash
hf upload WenjaDebug/schweizerdeutsch-demo veroeffentlichung/release/out/space . --repo-type space
```

Der Space baut einige Minuten und lädt dann das Modell (2.9 GB). Live-Text während der Aufnahme ist dort aus,
damit das GPU-Kontingent für ganze Aufnahmen reicht.

---

## Wie die App aufgebaut ist

| Datei | Aufgabe |
|---|---|
| `engine.py` | Modell laden (faster-whisper, transformers oder Demo), Audio lesen, Text Satz für Satz erzeugen |
| `server.py` | Webserver (FastAPI): Seite ausliefern, `POST /api/transcribe`, `GET /api/info`, Doku unter `/api/docs` |
| `static/index.html`, `style.css`, `app.js` | die Seite: Aufnahme, Wellenform, Text, Verlauf, Grafik pro Kanton |
| `app_config.json` | Name, Texte, Ergebnisse, Beispiele: alles, was auf der Seite steht |
| `diktat.py` | Diktieren per Taste in jedes Programm |
| `update_stats.py` | rechnet die Kantonswerte aus den Ergebnis-CSVs in `app_config.json` |
| `space/app.py` | Start auf Hugging Face (ZeroGPU), nutzt `server.py` und `engine.py` |

Design: eine Schrift (Instrument Sans, in normaler und schmaler Breite), linksbündiges Raster wie in der
Schweizer Grafik, Rot nur als Signal (Aufnahme, unser Modell, Fehler). Hell und dunkel folgen der
System-Einstellung, der Knopf oben rechts schaltet um.
