# Gschribe: Schweizerdeutsch reden, Hochdeutsch lesen

**Spracherkennung für Schweizerdeutsch.** Ein feinabgestimmtes Whisper-large-v3-Modell hört Schweizerdeutsch
und schreibt hochdeutschen Text, dazu eine Web-App für Handy und Computer und ein Diktier-Programm, das direkt
in Word und jedes andere Programm schreibt. Trainiert mit frei lizenzierten Daten und wenigen eigenen Aufnahmen.

*Swiss German speech recognition: a Whisper large-v3 fine-tune (LoRA) that turns Swiss German speech into
Standard German text, with a mobile-friendly web app and a push-to-talk dictation tool. English summary below.*

![Gschribe auf dem Computer und auf dem Handy](docs/gschribe.png)

| | |
|---|---|
| 🎙️ App ausprobieren | [huggingface.co/spaces/WenjaDebug/schweizerdeutsch-demo](https://huggingface.co/spaces/WenjaDebug/schweizerdeutsch-demo) |
| 🤗 Modell | [WenjaDebug/whisper-large-v3-schweizerdeutsch](https://huggingface.co/WenjaDebug/whisper-large-v3-schweizerdeutsch) |
| ⚡ Schnelle Version | [WenjaDebug/whisper-large-v3-schweizerdeutsch-ct2](https://huggingface.co/WenjaDebug/whisper-large-v3-schweizerdeutsch-ct2) (faster-whisper, int8, 1.5 GB) |

## Ergebnis (Lauf 6, Dezember 2026)

| Testset | Whisper large-v3 (Original) | Dieses Modell | Fehler weniger |
|---|---|---|---|
| Alle Dialektregionen (FHNW, 2900 Aufnahmen, 17 Kantone) | WER 0.241 · BLEU 58.1 | **WER 0.198 · BLEU 65.8** | −18 % |
| Berner Grossrat (SPC_R-Test, 100 Ausschnitte) | WER 0.180 | **WER 0.108** | −40 % |

Jeder Dialekt-Test-Satz stammt von Personen, die im Training nie vorkamen. Grösste Verbesserungen:
Graubünden 0.310 → 0.173, Freiburg 0.320 → 0.244, Aargau 0.243 → 0.192 (Kantonswerte von Lauf 5). Alle Kantone, Grenzen und Datenquellen stehen in der
[Model Card](https://huggingface.co/WenjaDebug/whisper-large-v3-schweizerdeutsch).

## Die App

**Web-App** (`app/server.py`): Aufnahme direkt im Browser, Datei-Upload oder Drag & Drop, der Text erscheint
Satz für Satz. Kopieren, Teilen und als Textdatei speichern, Verlauf auf dem Gerät, heller und dunkler Modus.
Auf dem Handy liegt der Aufnahmeknopf unten in Daumenreichweite, und die Seite lässt sich wie eine App auf dem
Startbildschirm ablegen. Im Browser wird die Aufnahme in 16-kHz-WAV umgewandelt, der Server (FastAPI) schickt
die Sätze als Stream zurück. Eine REST-Schnittstelle gibt es unter `/api/docs`.

**Diktieren in jedes Programm** (`app/diktat.py`): Taste gedrückt halten (Mac: rechte Option-Taste, Windows:
rechte Ctrl-Taste), Schweizerdeutsch reden, loslassen. Der hochdeutsche Text erscheint dort, wo der Cursor
steht: in Word, Mail, im Browser.

Beide nutzen denselben Modell-Code (`app/engine.py`): faster-whisper mit CTranslate2, auf Apple Silicon über
Metal (MPS), sonst auf der CPU (int8) oder einer NVIDIA-GPU. Die Online-Version auf Hugging Face (`app/space/app.py`)
ist dieselbe Seite und rechnet auf einer geteilten GPU (ZeroGPU).

```bash
python app/server.py --model WenjaDebug/whisper-large-v3-schweizerdeutsch-ct2          # Web-App: http://localhost:7860
python app/server.py --model ... --handy                       # auch vom Handy im WLAN (HTTPS)
python app/diktat.py --model WenjaDebug/whisper-large-v3-schweizerdeutsch-ct2          # Diktieren (pip install -r app/requirements_diktat.txt)
```

## Wie das Projekt entstanden ist

| Schritt | Was | Ergebnis (WER) |
|---|---|---|
| 1 | Baselines auf SPC_R gemessen (Whisper tiny, small, large-v3, Stichproben) | tiny 0.82, small 0.39, large-v3 0.18 |
| 2 | Whisper small auf dem Mac weitertrainiert (100–2000 Clips) | small 0.39 → 0.18 |
| 3 | Whisper large-v3 mit LoRA auf einer Cloud-GPU (RunPod A40), nur Berner Daten | 0.180 → 0.121 |
| 4 | Dialekt-Testset nach Personen aufgeteilt, Dialektdaten dazu (Lauf 3) | Dialekte 0.235 → 0.196, fast jede Region besser |
| 5 | Umwandlung für faster-whisper (CTranslate2) | doppelt so schnell, gleiche Genauigkeit |
| 6 | Experiment: 200 h unbeschriftete Zürcher Gemeinderats-Reden mit Pseudo-Labels (Lauf 4) | kein Gewinn: das Modell lernt aus eigenen Texten nichts Neues |
| 7 | 160 eigene Aufnahmen mit typischen Dialektwörtern (Poschte, Grosi, Töff …) dazu (Lauf 5) | eigene Testsätze 0.308 → 0.267, Dialekt-Test unverändert |
| 8 | Web-App für Handy und Computer, Diktier-Programm für Word & Co. | Antwort Satz für Satz, rund 0.3 s Rechenzeit pro Sekunde Audio auf einem MacBook (M4) |
| 9 | 62 Alltagswörter in je vier verschiedenen Sätzen aufgenommen (Lauf 6, veröffentlichtes Modell) | Berner Grossrat 0.111 → 0.108, Dialekt-Test praktisch gleich (0.196 → 0.198) |

Eine wichtige Lehre: **Vielfalt schlägt Menge.** Knapp 5 h echt beschriftete Aufnahmen aus allen Regionen
brachten deutlich mehr als 40 h zusätzliche, automatisch beschriftete Zürcher Daten.

## Ordner

| Ordner | Inhalt |
|---|---|
| `experiments/` | erste Schritte: Umgebung prüfen, Daten ansehen, Baseline, Whisper small auf dem Mac |
| `training/train.py` | Training (voll oder LoRA), mit `--dialekt` (Dialektdaten), `--eigene` (eigene Aufnahmen) und `--aug` |
| `evaluation/` | `baseline.py` (SPC_R-Test), `eval_dialekt.py` (Dialekt-Test pro Kanton), `split_dialekt.py` |
| `data/dialekt_split.tsv` | feste Aufteilung des FHNW-Dialekt-Testsets nach Personen (Prüfsumme in `train.py`) |
| `inference/` | `convert_ct2.py` (→ faster-whisper), `bench.py` (Geschwindigkeit messen) |
| `pseudo_labels/` | Pseudo-Labeling und Zweitmeinungs-Filter (Lauf 4) |
| `app/` | **Gschribe**: Web-App (`server.py`, `static/`), Diktier-Programm (`diktat.py`), gemeinsamer Modell-Code (`engine.py`) |
| `demo/app.py` | einfache Gradio-Demo, auch Vergleich zweier Modelle |
| `release/` | erzeugt Model Cards, dieses README und den Hugging Face Space aus `config.json` |

## Selbst ausprobieren

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python demo/app.py --model WenjaDebug/whisper-large-v3-schweizerdeutsch          # oder einen lokalen Ordner
```

Training auf einer GPU (z.B. RunPod, `pip install -r requirements_gpu.txt`):

```bash
python -u training/train.py --model openai/whisper-large-v3 --lora --train-clips 2000 --dialekt --aug \
    --split-file data/dialekt_split.tsv --max-steps 1600 --out models/large-v3-dialekt
python evaluation/eval_dialekt.py --model models/large-v3-dialekt/best --split-file data/dialekt_split.tsv --only test
```

Die Skripte werden aus dem Hauptordner gestartet. Die Dialekt-Aufnahmen selbst sind nicht im Repository;
sie kommen von der FHNW (siehe unten).

## English summary

Fine-tuned Whisper large-v3 with LoRA (r=64) on 79 h of Bernese parliament speech (SPC_R) plus
4.8 h of read speech from all Swiss German dialect regions (speaker-disjoint split). Results (Lauf 6, Dezember 2026):

| Test set | Whisper large-v3 (original) | This model | Relative WER reduction |
|---|---|---|---|
| All dialect regions (FHNW, 2900 recordings, 17 cantons) | WER 0.241 · BLEU 58.1 | **WER 0.198 · BLEU 65.8** | −18 % |
| Bern parliament (SPC_R test, 100 clips) | WER 0.180 | **WER 0.108** | −40 % |

Includes training/evaluation code, a CTranslate2 conversion that runs twice as fast on Apple Silicon,
the Gschribe web app (FastAPI + vanilla JS, in-browser recording, streaming results, installable on phones),
a push-to-talk dictation tool that types into any application, and a (negative) pseudo-labeling experiment
on 200 h of unlabeled Zurich city-council speech.

## Daten und Lizenzen / Data and licenses

- Code: MIT (siehe `LICENSE`).
- Whisper large-v3: OpenAI, MIT.
- SPC_R: FHNW i4ds, [i4ds/spc_r](https://huggingface.co/datasets/i4ds/spc_r), CC BY 4.0.
- All Swiss German Dialects Test Set: FHNW i4ds, MIT ([cs.technik.fhnw.ch/i4ds-datasets](https://cs.technik.fhnw.ch/i4ds-datasets)).
- Gemeinderat Zürich (nur für das Experiment in `pseudo_labels/`, nicht im veröffentlichten Modell): FHNW i4ds, MIT.
- Schrift der App: Instrument Sans, SIL Open Font License (`app/static/fonts/OFL.txt`).

Autor: Benjamin Dorn
