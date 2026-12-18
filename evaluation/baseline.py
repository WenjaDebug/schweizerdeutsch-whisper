"""Whisper auf dem Test-Split messen (Original oder eigenes Modell).

Neu (Schritt 4): auf NVIDIA-GPU automatisch float16 und grössere Batches; eigene Modelle
bekommen einen eindeutigen CSV-Namen (models/x/best -> results/x_best_test.csv).

Beispiele:
  python baseline.py --model openai/whisper-small --n 50
  python baseline.py --model openai/whisper-large-v3 --n 50

Wenn die Textspalte nicht "text" heisst, mit --text-col angeben
(siehe Ausgabe von explore_spc.py).
Ergebnisse: results/<modell>_<split>.csv und eine Zeile mit WER und BLEU.
"""
import argparse
import io
import re
import time
from pathlib import Path

import jiwer
import librosa
import pandas as pd
import sacrebleu
import torch
from datasets import Audio, load_dataset
from transformers import pipeline

p = argparse.ArgumentParser()
p.add_argument("--model", default="openai/whisper-small")
p.add_argument("--dataset", default="i4ds/spc_r")
p.add_argument("--split", default="test")
p.add_argument("--n", type=int, default=50, help="Anzahl Beispiele")
p.add_argument("--audio-col", default="audio")
p.add_argument("--text-col", default="text")
p.add_argument("--batch-size", type=int, default=4)  # 16 war für large-v3 auf 24 GB zu viel (Beam Search)
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Modell {args.model} auf {device}")

ds = load_dataset(args.dataset, split=args.split, streaming=True)
ds = ds.cast_column(args.audio_col, Audio(decode=False))

audios, refs = [], []
for ex in ds:
    if len(audios) >= args.n:
        break
    a, _ = librosa.load(io.BytesIO(ex[args.audio_col]["bytes"]), sr=16000)
    audios.append(a)
    refs.append(ex[args.text_col])
print(f"{len(audios)} Beispiele geladen, {sum(len(a) for a in audios) / 16000 / 60:.1f} Minuten Audio")

asr = pipeline("automatic-speech-recognition", model=args.model, device=device,
               chunk_length_s=30, dtype=torch.float16 if device == "cuda" else torch.float32)
t0 = time.time()
outs = asr([{"raw": a, "sampling_rate": 16000} for a in audios],
           batch_size=args.batch_size,
           generate_kwargs={"language": "german", "task": "transcribe",
                            "max_new_tokens": 200})
hyps = [o["text"].strip() for o in outs]
print(f"Transkription: {time.time() - t0:.0f} s")


def norm(s):
    """Kleinbuchstaben, ohne Satzzeichen: wir messen Wörter, nicht Kommas."""
    s = s.lower().replace("ß", "ss")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


R = [norm(r) for r in refs]
H = [norm(h) for h in hyps]
keep = [i for i, r in enumerate(R) if r]  # leere Referenzen würden jiwer abstürzen lassen
wer = jiwer.wer([R[i] for i in keep], [H[i] for i in keep])
bleu = sacrebleu.corpus_bleu([hyps[i] for i in keep], [[refs[i] for i in keep]]).score
per = [jiwer.wer(R[i], H[i]) if R[i] else None for i in range(len(R))]

Path("results").mkdir(exist_ok=True)
name = args.model.split("/")[-1] if args.model.startswith("openai/") else \
    "_".join(x for x in Path(args.model).parts if x not in ("models", "."))
out = Path("results") / f"{name}_{args.split}.csv"
pd.DataFrame({"referenz": refs, "whisper": hyps, "wer": per}).to_csv(out, index=False)

print(f"\n== {args.model} | {args.dataset}[{args.split}] | n={len(keep)} ==")
print(f"WER  = {wer:.3f}   (je tiefer desto besser)")
print(f"BLEU = {bleu:.1f}   (je höher desto besser)")
print(f"Einzelergebnisse: {out}")
