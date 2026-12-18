"""Gschribe-Diktat: Taste halten, Schweizerdeutsch reden, loslassen. Der hochdeutsche Text erscheint dort,
wo der Cursor steht: in Word, Mail, Notizen, im Browser, überall.

Start (im Projektordner, .venv aktiv):
    python app/diktat.py --model models/large-v3-lauf5-ct2-int8

Bedienung (Standard):
    Mac:      rechte Option-Taste (⌥) gedrückt halten, reden, loslassen
    Windows:  rechte Ctrl-Taste gedrückt halten, reden, loslassen
    Andere Taste:   --taste f8      (oder z.B. ctrl_r, alt_r, cmd_r, f9)
    Ohne Halten:    --modus umschalten   (einmal drücken = Start, nochmals drücken = Stopp)
    Beenden:        Ctrl+C im Terminal

Was passiert dabei?
    1. Solange die Taste gedrückt ist, nimmt das Programm vom Mikrofon auf (16 kHz, mono).
    2. Beim Loslassen schreibt das Modell die Aufnahme ab (gleicher Code wie die Web-App: engine.py).
    3. Der Text wird kurz in die Zwischenablage gelegt und mit Cmd+V / Ctrl+V eingefügt.
       Danach kommt der alte Inhalt der Zwischenablage zurück.

Einmalig auf dem Mac erlauben (Systemeinstellungen > Datenschutz & Sicherheit):
    - Mikrofon:            Terminal (bzw. das Programm, in dem du das Skript startest)
    - Bedienungshilfen:    Terminal  (damit es Cmd+V senden darf)
    - Eingabeüberwachung:  Terminal  (damit es die Taste bemerkt)
    Danach Terminal ganz beenden (Cmd+Q) und neu öffnen.

Zusätzliche Pakete:  pip install -r app/requirements_diktat.txt
Nur testen, ohne Tasten und Mikrofon:  python app/diktat.py --model ... --probe app/examples/bern.flac
"""
import argparse
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))

import numpy as np  # noqa: E402

from engine import SR, Engine, read_audio  # noqa: E402

MAC = platform.system() == "Darwin"
WIN = platform.system() == "Windows"

p = argparse.ArgumentParser(description="Diktieren mit dem Schweizerdeutsch-Modell, in jedes Programm")
p.add_argument("--model", default="models/large-v3-lauf5-ct2-int8")
p.add_argument("--device", default="auto")
p.add_argument("--beam", type=int, default=5, help="5 = genauer (Standard), 1 = schneller")
p.add_argument("--keine-wortliste", action="store_true", help="wortliste.tsv nicht anwenden")
p.add_argument("--compute", default="auto")
p.add_argument("--taste", default="alt_r" if MAC else "ctrl_r",
               help="Taste zum Halten, z.B. alt_r (rechte Option), ctrl_r, cmd_r, f8, f9")
p.add_argument("--modus", choices=["halten", "umschalten"], default="halten")
p.add_argument("--max-sec", type=int, default=120, help="längste Aufnahme")
p.add_argument("--kein-ton", action="store_true", help="keine Start-/Stopp-Töne")
p.add_argument("--probe", default=None, help="nur diese Audiodatei abschreiben und den Text ausgeben (Test)")
args = p.parse_args()


def ton(art):
    """Kurzer Ton als Rückmeldung (Start, Stopp, Fehler). Läuft nebenher, damit die Tastatur nie wartet."""
    if not args.kein_ton:
        threading.Thread(target=_ton, args=(art,), daemon=True).start()


def _ton(art):
    try:
        if MAC:
            datei = {"start": "Tink", "stopp": "Pop", "fehler": "Basso"}[art]
            subprocess.Popen(["afplay", f"/System/Library/Sounds/{datei}.aiff"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif WIN:
            import winsound
            winsound.Beep({"start": 880, "stopp": 660, "fehler": 220}[art], 90)
        else:
            print("\a", end="", flush=True)
    except Exception:
        pass


engine = Engine(args.model, device=args.device, compute=args.compute, beam_size=args.beam,
                wortliste=not args.keine_wortliste)

if args.probe:
    audio = read_audio(open(args.probe, "rb").read())
    t0 = time.time()
    print(engine.text(audio))
    print(f"({len(audio) / SR:.1f} s Audio, {time.time() - t0:.1f} s Rechenzeit)")
    sys.exit(0)

import pyperclip  # noqa: E402
import sounddevice as sd  # noqa: E402
from pynput import keyboard  # noqa: E402


# ---------------------------------------------------------------- Taste bestimmen
def taste_aus_name(name):
    name = name.lower().strip()
    if hasattr(keyboard.Key, name):
        return getattr(keyboard.Key, name)
    if len(name) == 1:
        return keyboard.KeyCode.from_char(name)
    raise SystemExit(f"Unbekannte Taste: {name}. Beispiele: alt_r, ctrl_r, cmd_r, f8")


TASTE = taste_aus_name(args.taste)
kbd = keyboard.Controller()


# ---------------------------------------------------------------- Aufnahme
class Recorder:
    def __init__(self):
        self.frames, self.active, self.t0 = [], False, 0.0
        self.stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32", callback=self._cb, blocksize=1600)
        self.stream.start()  # Mikrofon bleibt offen, damit der Anfang des ersten Worts nicht fehlt

    def _cb(self, indata, frames, t, status):
        if self.active:
            self.frames.append(indata[:, 0].copy())
            if time.time() - self.t0 > args.max_sec:
                beenden()

    def start(self):
        self.frames, self.t0, self.active = [], time.time(), True

    def stop(self):
        self.active = False
        frames, self.frames = self.frames, []
        return np.concatenate(frames) if frames else np.zeros(0, np.float32)


rec = Recorder()
lock = threading.Lock()  # nie zwei Abschriften gleichzeitig einfügen


# ---------------------------------------------------------------- Einfügen
def kopieren(text, versuche=5):
    """In die Zwischenablage legen. Windows: kurz besetzt (z.B. Zwischenablage-Verlauf) -> nochmals versuchen."""
    for i in range(versuche):
        try:
            pyperclip.copy(text)
            return True
        except Exception:
            time.sleep(0.1 * (i + 1))
    return False


# Taste V: auf dem Mac direkt als Tastencode (9), sonst sucht pynput das Tastaturlayout und kann abstürzen
TASTE_V = keyboard.KeyCode.from_vk(9) if MAC else keyboard.KeyCode.from_char("v")


def einfuegen(text):
    alt = ""
    try:
        alt = pyperclip.paste()  # "" wenn ein Bild/Dateien drin sind: dann nichts zurücklegen
    except Exception:
        pass
    if not kopieren(text):
        ton("fehler")
        print("  Zwischenablage besetzt, Text nicht eingefügt:", text, flush=True)
        return
    time.sleep(0.05)
    mod = keyboard.Key.cmd if MAC else keyboard.Key.ctrl
    with kbd.pressed(mod):
        kbd.press(TASTE_V)
        kbd.release(TASTE_V)
    time.sleep(1.0)  # Word & Co. holen den Inhalt nicht sofort
    if alt:
        kopieren(alt)


def beenden():
    """Aufnahme sofort stoppen (im Tasten-Thread) und das Abschreiben nebenher starten."""
    if not rec.active:
        return
    audio = rec.stop()
    threading.Thread(target=fertig, args=(audio,), daemon=True).start()


def fertig(audio):
    dauer = len(audio) / SR
    if dauer < 0.4:
        print("  (zu kurz, nichts eingefügt)", flush=True)
        return
    ton("stopp")
    print(f"  {dauer:.1f} s aufgenommen, schreibe ab ...", end="", flush=True)
    with lock:
        t0 = time.time()
        try:
            text = engine.text(audio)
        except Exception as e:
            ton("fehler")
            print(f" Fehler: {e}", flush=True)
            return
        if not text:
            print(" nichts verstanden.", flush=True)
            return
        print(f" {time.time() - t0:.1f} s\n  » {text}", flush=True)
        einfuegen(text + " ")


# ---------------------------------------------------------------- Tasten beobachten
gehalten = False      # Taste ist gerade unten (Windows wiederholt gehaltene Tasten: nur das erste Drücken zählt)
abgebrochen = False


def gleich(k):
    return k == TASTE or (hasattr(k, "vk") and hasattr(TASTE, "vk") and k.vk == TASTE.vk)


def on_press(k):
    global gehalten, abgebrochen
    if gleich(k):
        if gehalten:  # automatische Wiederholung
            return
        gehalten = True
        if args.modus == "umschalten":
            if rec.active:
                beenden()
            else:
                rec.start(); ton("start"); print("● Aufnahme läuft ...", flush=True)
            return
        abgebrochen = False
        rec.start(); ton("start"); print("● Aufnahme läuft ...", flush=True)
    elif gehalten and args.modus == "halten" and rec.active:
        # Andere Taste dazu (z.B. Option+G für @): das war ein Tastenkürzel, kein Diktat
        abgebrochen = True
        rec.stop()
        print("  (Tastenkürzel erkannt, Aufnahme verworfen)", flush=True)


def on_release(k):
    global gehalten
    if not gleich(k):
        return
    gehalten = False
    if args.modus == "halten" and not abgebrochen:
        beenden()


namen = {"alt_r": "rechte Option-Taste (⌥)" if MAC else "rechte Alt-Taste", "ctrl_r": "rechte Ctrl-Taste",
         "cmd_r": "rechte Cmd-Taste (⌘)"}
tname = namen.get(args.taste, args.taste.upper())
print("\n" + "=" * 62)
if args.modus == "halten":
    print(f"  Gschribe-Diktat bereit. {tname} halten, reden, loslassen.")
else:
    print(f"  Gschribe-Diktat bereit. {tname} drücken = Start, nochmals = Stopp.")
print("  Der Text erscheint dort, wo der Cursor steht. Beenden: Ctrl+C")
print("=" * 62 + "\n", flush=True)

try:
    with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
        while listener.is_alive():  # mit Pause, damit Ctrl+C auch unter Windows wirkt
            listener.join(0.5)
except KeyboardInterrupt:
    print("\nTschüss!")
finally:
    rec.stream.stop()
