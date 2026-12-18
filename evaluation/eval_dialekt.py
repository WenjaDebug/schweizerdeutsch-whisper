"""Misst ein Modell auf dem FHNW-Dialekt-Testset, aufgeteilt nach Kanton.

Braucht:
  data/dialekt_test/split.tsv                 (von split_dialekt.py, fest)
  data/dialekt_test/Clickworker_Test_Set/clips/*.flac   (aus clips.tar entpackt)

Beispiele:
  python eval_dialekt.py --model models/large-v3-spc-2000/best
  python eval_dialekt.py --model openai/whisper-large-v3
  python eval_dialekt.py --model ... --only test      # nur der feste Testteil (für spätere Vergleiche)

Ausgabe: WER/BLEU gesamt, für den Testteil und pro Kanton,
dazu results/dialekt_<modell>.csv mit jeder einzelnen Aufnahme.
"""
import argparse
import csv
import re
import time
from collections import defaultdict
from pathlib import Path

import jiwer
import librosa
import pandas as pd
import sacrebleu
import torch
from transformers import pipeline
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--split-file", default="data/dialekt_test/split.tsv")
p.add_argument("--clips", default="data/dialekt_test/Clickworker_Test_Set/clips")
p.add_argument("--only", choices=["all", "test", "train"], default="all")
p.add_argument("--batch-size", type=int, default=8 if torch.cuda.is_available() else 1,
               help="8 auf NVIDIA, 1 auf dem Mac (mehr passt dort wegen Beam Search nicht in den Speicher)")
p.add_argument("--limit", type=int, default=0, help="nur die ersten N Aufnahmen (zum Testen der Geschwindigkeit)")
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.float16 if device != "cpu" else torch.float32

rows = list(csv.DictReader(open(args.split_file, encoding="utf-8"), delimiter="\t"))
if args.only != "all":
    rows = [r for r in rows if r["split"] == args.only]
if args.limit:
    rows = rows[:args.limit]
print(f"Modell {args.model} auf {device}, {len(rows)} Aufnahmen ({args.only})", flush=True)


def norm(s):
    """Gleich wie in baseline.py: Kleinbuchstaben, ohne Satzzeichen."""
    s = s.lower().replace("ß", "ss")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


asr = pipeline("automatic-speech-recognition", model=args.model, device=device, dtype=dtype)


def audio_iter():
    for r in rows:
        a, _ = librosa.load(Path(args.clips) / r["path"], sr=16000)
        yield {"raw": a, "sampling_rate": 16000}


t0 = time.time()
hyps = []
for i, out in enumerate(asr(audio_iter(), batch_size=args.batch_size,
                            generate_kwargs={"language": "german", "task": "transcribe",
                                             "max_new_tokens": 200})):
    hyps.append(out["text"].strip())
    if (i + 1) % 500 == 0:
        print(f"  {i + 1}/{len(rows)}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
print(f"Transkription: {(time.time() - t0) / 60:.1f} min")


def score(idx):
    R = [norm(rows[i]["sentence"]) for i in idx]
    H = [norm(hyps[i]) for i in idx]
    wer = jiwer.wer(R, H)
    bleu = sacrebleu.corpus_bleu([hyps[i] for i in idx], [[rows[i]["sentence"] for i in idx]]).score
    return wer, bleu


name = args.model.rstrip("/").split("/")[-1] if args.model.startswith("openai/") else \
    "_".join(x for x in Path(args.model).parts if x not in ("models", "."))
print(f"\n== {args.model} | Dialekt-Testset ({args.only}) ==")
groups = {"gesamt": range(len(rows))}
if args.only == "all":
    groups["Testteil"] = [i for i, r in enumerate(rows) if r["split"] == "test"]
for g, idx in groups.items():
    w, b = score(list(idx))
    print(f"{g:10s} n={len(idx):5d}   WER {w:.3f}   BLEU {b:.1f}")

print("\nPro Kanton (sortiert nach Fehlerquote):")
by_acc = defaultdict(list)
for i, r in enumerate(rows):
    by_acc[r["accent"]].append(i)
res = sorted(((a, len(idx), *score(idx)) for a, idx in by_acc.items()), key=lambda x: -x[2])
for a, n, w, b in res:
    print(f"  {a:3s} n={n:5d}   WER {w:.3f}   BLEU {b:5.1f}")

Path("results").mkdir(exist_ok=True)
out = Path("results") / f"dialekt_{name}_{args.only}.csv"
pd.DataFrame({"path": [r["path"] for r in rows], "kanton": [r["accent"] for r in rows],
              "split": [r["split"] for r in rows], "referenz": [r["sentence"] for r in rows],
              "modell": hyps,
              "wer": [jiwer.wer(norm(r["sentence"]), norm(h)) for r, h in zip(rows, hyps)]}
             ).to_csv(out, index=False)
print(f"\nEinzelergebnisse: {out}")
