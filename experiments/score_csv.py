"""Berechnet WER und BLEU aus einer results/*.csv, optional nur für die ersten N Zeilen.

So vergleichst du Modelle fair auf denselben Clips, auch wenn sie mit
unterschiedlichem --n gelaufen sind:

  python score_csv.py results/whisper-small_test.csv --n 10
  python score_csv.py results/whisper-large-v3_test.csv --n 10
"""
import argparse
import re

import jiwer
import pandas as pd
import sacrebleu

p = argparse.ArgumentParser()
p.add_argument("csv")
p.add_argument("--n", type=int, default=None, help="nur die ersten N Zeilen")
args = p.parse_args()

df = pd.read_csv(args.csv).fillna("")
if args.n:
    df = df.head(args.n)


def norm(s):
    s = str(s).lower().replace("ß", "ss")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


R = [norm(x) for x in df["referenz"]]
H = [norm(x) for x in df["whisper"]]
keep = [i for i, r in enumerate(R) if r]
wer = jiwer.wer([R[i] for i in keep], [H[i] for i in keep])
bleu = sacrebleu.corpus_bleu([df["whisper"].iloc[i] for i in keep],
                             [[df["referenz"].iloc[i] for i in keep]]).score
print(f"{args.csv}: n={len(keep)}  WER={wer:.3f}  BLEU={bleu:.1f}")
