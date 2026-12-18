"""Schreibt unbeschriftete Aufnahmen (Gemeinderat Zürich) mit unserem Modell ab: Pseudo-Labels.

Läuft auf dem Pod (NVIDIA). Trainiert NICHT, sondern erzeugt nur Abschnitte + Text + Sicherheitswerte.
Morgen prüfen wir die Qualität und filtern, erst danach wird trainiert.

Was es macht:
  1. Sucht alle Audiodateien unter --input (auch direkt in .zip-Dateien, ohne Entpacken).
  2. Mischt die Reihenfolge fest (seed 42), damit die Stunden über viele Sitzungen verteilt sind.
  3. Teilt jede Aufnahme mit Spracherkennung (VAD) in Abschnitte bis 30 s und schreibt sie ab.
  4. Speichert jeden Abschnitt als 16-kHz-WAV und eine Zeile in segments.jsonl mit Text,
     avg_logprob (Sicherheit), compression_ratio (Wiederholungen), no_speech_prob.
  5. Hört nach --hours Stunden Audio auf. Kann abgebrochen und neu gestartet werden (macht dort weiter).

Beispiel:
  python -u pseudo_label.py --input data/zh_raw --model models/large-v3-spc-dialekt-ct2-int8 --hours 200
"""
import argparse
import io
import json
import random
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import av
from faster_whisper import BatchedInferencePipeline, WhisperModel

AUDIO = {".wav", ".mp3", ".flac", ".m4a", ".mp4", ".ogg", ".opus", ".aac", ".wma", ".mkv", ".webm", ".mpeg", ".mpg"}

p = argparse.ArgumentParser()
p.add_argument("--input", default="data/zh_raw")
p.add_argument("--model", default="models/large-v3-spc-dialekt-ct2-int8")
p.add_argument("--out", default="data/zh_pseudo")
p.add_argument("--hours", type=float, default=200)
p.add_argument("--batch-size", type=int, default=16)
p.add_argument("--compute-type", default="float16")
p.add_argument("--device", default="cuda")
p.add_argument("--list-only", action="store_true", help="nur zeigen, was gefunden wurde")
args = p.parse_args()

# ---- 1. Audiodateien finden (auch in ZIPs) ----
items = []  # (anzeige_name, quelle) quelle = Path oder (zip_pfad, mitglied)
other = {}
for f in sorted(Path(args.input).rglob("*")):
    if not f.is_file():
        continue
    ext = f.suffix.lower()
    if ext in AUDIO:
        items.append((str(f.relative_to(args.input)), f))
    elif ext == ".zip":
        with zipfile.ZipFile(f) as z:
            for m in z.namelist():
                if Path(m).suffix.lower() in AUDIO:
                    items.append((f"{f.name}/{m}", (f, m)))
                elif not m.endswith("/"):
                    other[Path(m).suffix.lower() or "(ohne)"] = other.get(Path(m).suffix.lower() or "(ohne)", 0) + 1
    else:
        other[ext or "(ohne)"] = other.get(ext or "(ohne)", 0) + 1

exts = {}
for n, _ in items:
    exts[Path(n).suffix.lower()] = exts.get(Path(n).suffix.lower(), 0) + 1
print(f"Gefunden: {len(items)} Audiodateien {exts}; andere Dateien: {other}", flush=True)
for n, _ in items[:5]:
    print("  z.B.", n)
if not items:
    sys.exit("Keine Audiodateien gefunden. Bitte Screenshot schicken.")
if args.list_only:
    sys.exit(0)

random.Random(42).shuffle(items)

# ---- 2. Fortsetzen, falls schon etwas da ist ----
out = Path(args.out)
(out / "wav").mkdir(parents=True, exist_ok=True)
done_file = out / "done.txt"
done = set(done_file.read_text(encoding="utf-8").splitlines()) if done_file.exists() else set()
seg_file = out / "segments.jsonl"
secs_done = 0.0
if seg_file.exists():
    for line in open(seg_file, encoding="utf-8"):
        secs_done += json.loads(line)["dauer"]
print(f"Schon erledigt: {len(done)} Dateien, {secs_done / 3600:.1f} h Sprache", flush=True)

model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
pipe = BatchedInferencePipeline(model=model)


def decode(f):
    """Beliebiges Audio -> 16 kHz mono float32 (direkt mit PyAV, unabhängig von der av-Version)."""
    with av.open(f) as c:
        rs = av.AudioResampler(format="s16", layout="mono", rate=16000)
        parts = []
        for fr in c.decode(c.streams.audio[0]):
            parts += [r.to_ndarray() for r in rs.resample(fr)]
        parts += [r.to_ndarray() for r in rs.resample(None)]
    return np.concatenate(parts, axis=1).flatten().astype(np.float32) / 32768.0


def load(src):
    if isinstance(src, tuple):
        with zipfile.ZipFile(src[0]) as z:
            return decode(io.BytesIO(z.read(src[1])))
    return decode(str(src))


t0 = time.time()
audio_secs = 0.0
for k, (name, src) in enumerate(items):
    if secs_done >= args.hours * 3600:
        break
    if name in done:
        continue
    try:
        audio = load(src)
    except Exception as e:  # kaputte Datei: überspringen, nicht abbrechen
        print(f"  ! {name}: {e}", flush=True)
        with open(done_file, "a", encoding="utf-8") as d:
            d.write(name + "\n")
        continue
    audio_secs += len(audio) / 16000
    segs, _ = pipe.transcribe(audio, language="de", task="transcribe", batch_size=args.batch_size,
                              beam_size=1, without_timestamps=True, log_progress=False)
    stem = f"{k:05d}"
    with open(seg_file, "a", encoding="utf-8") as fo:
        for i, s in enumerate(segs):
            a = audio[int(s.start * 16000):int(s.end * 16000)]
            if len(a) < 16000 * 1.0:  # kürzer als 1 s: weglassen
                continue
            wav = out / "wav" / f"{stem}_{i:04d}.wav"
            sf.write(wav, a.astype(np.float32), 16000, subtype="PCM_16")
            fo.write(json.dumps({"wav": str(wav.relative_to(out)), "quelle": name,
                                 "start": round(s.start, 2), "ende": round(s.end, 2),
                                 "dauer": round(len(a) / 16000, 2), "text": s.text.strip(),
                                 "avg_logprob": round(s.avg_logprob, 4),
                                 "compression_ratio": round(s.compression_ratio, 3),
                                 "no_speech_prob": round(s.no_speech_prob, 4)}, ensure_ascii=False) + "\n")
            secs_done += len(a) / 16000
    with open(done_file, "a", encoding="utf-8") as d:
        d.write(name + "\n")
    el = time.time() - t0
    print(f"  {k + 1}/{len(items)} {name[:50]}  Sprache gesamt {secs_done / 3600:.1f} h  "
          f"({el / 60:.0f} min, Faktor {el / max(audio_secs, 1):.3f})", flush=True)

print(f"\nFertig: {secs_done / 3600:.1f} h Sprache in {seg_file}  ({(time.time() - t0) / 60:.0f} min)")
