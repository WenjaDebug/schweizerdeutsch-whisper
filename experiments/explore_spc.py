"""Schritt 2a: SPC_R anschauen, ohne den ganzen Datensatz (ca. 555 h) zu laden.

Aufruf:  python explore_spc.py
Streamt nur ein paar Beispiele, speichert sie als WAV in data/samples/ und
zeigt, welche Spalten es gibt. Die WAVs kannst du im Finder anhören.
"""
import io
from pathlib import Path

import librosa
import soundfile as sf
from datasets import Audio, load_dataset, load_dataset_builder

DATASET = "i4ds/spc_r"
OUT = Path("data/samples")
OUT.mkdir(parents=True, exist_ok=True)

info = load_dataset_builder(DATASET).info
print("Spalten:", list(info.features.keys()))
print("Splits:", {k: v.num_examples for k, v in (info.splits or {}).items()})

ds = load_dataset(DATASET, split="train", streaming=True)
ds = ds.cast_column("audio", Audio(decode=False))  # wir dekodieren selbst, das ist robust

for i, ex in enumerate(ds):
    if i >= 5:
        break
    audio, sr = librosa.load(io.BytesIO(ex["audio"]["bytes"]), sr=16000)
    path = OUT / f"spc_{i}.wav"
    sf.write(path, audio, 16000)
    others = {k: v for k, v in ex.items() if k != "audio"}
    print(f"\n--- Beispiel {i}: {len(audio) / 16000:.1f} s -> {path}")
    for k, v in others.items():
        print(f"  {k}: {str(v)[:200]}")
