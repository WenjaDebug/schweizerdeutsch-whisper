"""Zweitmeinung: Das ORIGINALE Whisper large-v3 schreibt die gleichen Zürcher Abschnitte nochmals ab.

Wo unser Lauf-3-Modell und das Original fast gleich schreiben, ist der Text sehr wahrscheinlich richtig.
Nur diese Abschnitte nehmen wir später ins Training.

Liest:     data/zh_pseudo/segments.jsonl  (von pseudo_label.py)
Schreibt:  data/zh_pseudo/zweitmeinung.jsonl  (pro Abschnitt: beide Texte + WER zwischen ihnen)
Kann abgebrochen und neu gestartet werden (macht dort weiter).

Beispiel:
  export HF_HOME=/workspace/hf
  python -u second_opinion.py
"""
import argparse
import bisect
import json
import re
import time
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
from faster_whisper import BatchedInferencePipeline, WhisperModel

p = argparse.ArgumentParser()
p.add_argument("--dir", default="data/zh_pseudo")
p.add_argument("--model", default="large-v3", help="Original von OpenAI (wird automatisch geladen)")
p.add_argument("--device", default="cuda")
p.add_argument("--compute-type", default="float16")
p.add_argument("--batch-size", type=int, default=16)
p.add_argument("--group", type=int, default=64, help="so viele Abschnitte pro Durchgang")
args = p.parse_args()

d = Path(args.dir)
segs = [json.loads(x) for x in open(d / "segments.jsonl", encoding="utf-8")]
out_file = d / "zweitmeinung.jsonl"
done = set()
if out_file.exists():
    done = {json.loads(x)["wav"] for x in open(out_file, encoding="utf-8")}
todo = [s for s in segs if s["wav"] not in done]
print(f"{len(segs)} Abschnitte, schon erledigt {len(done)}, noch {len(todo)}", flush=True)


def norm(s):
    s = s.lower().replace("ß", "ss")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def wer(a, b):
    a, b = norm(a), norm(b)
    if not a:
        return 0.0 if not b else 1.0
    return jiwer.wer(a, b)


model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
pipe = BatchedInferencePipeline(model=model)

t0 = time.time()
n = 0
for g in range(0, len(todo), args.group):
    group = todo[g:g + args.group]
    audios = [sf.read(d / s["wav"], dtype="float32")[0] for s in group]
    starts, pos = [], 0
    for a in audios:
        starts.append(pos)
        pos += len(a)
    clips = [{"start": st / 16000, "end": (st + len(a)) / 16000} for st, a in zip(starts, audios)]
    texts = [[] for _ in group]
    res, _ = pipe.transcribe(np.concatenate(audios), clip_timestamps=clips, language="de", task="transcribe",
                             batch_size=args.batch_size, beam_size=1, without_timestamps=True)
    offs = [c["start"] for c in clips]
    for r in res:
        i = max(0, bisect.bisect_right(offs, r.start + 0.01) - 1)
        texts[i].append(r.text.strip())
    with open(out_file, "a", encoding="utf-8") as fo:
        for s, t in zip(group, texts):
            orig = " ".join(t)
            fo.write(json.dumps({"wav": s["wav"], "dauer": s["dauer"], "text": s["text"], "original": orig,
                                 "wer_zwischen": round(wer(s["text"], orig), 4)}, ensure_ascii=False) + "\n")
    n += len(group)
    if (g // args.group) % 20 == 0:
        el = time.time() - t0
        print(f"  {len(done) + n}/{len(segs)}  ({el / 60:.0f} min, noch ca. {el / n * (len(todo) - n) / 60:.0f} min)",
              flush=True)

R = [json.loads(x) for x in open(out_file, encoding="utf-8")]
tot = sum(r["dauer"] for r in R) / 3600
print(f"\nFertig: {len(R)} Abschnitte, {tot:.1f} h  ({(time.time() - t0) / 60:.0f} min)")
for lim in (0.0, 0.1, 0.2, 0.3):
    h = sum(r["dauer"] for r in R if r["wer_zwischen"] <= lim) / 3600
    print(f"  Übereinstimmung WER <= {lim:.1f}: {h:6.1f} h ({100 * h / max(tot, 1e-9):.0f}%)")
