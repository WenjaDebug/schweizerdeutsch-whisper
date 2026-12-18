"""Schritt 3: Mini-Fine-Tuning von Whisper-small auf SPC_R (Berndeutsch -> Hochdeutsch).

Aufruf (Standard = kleiner Testlauf):
    python finetune_small.py
Mehr Daten / mehr Schritte:
    python finetune_small.py --train-clips 200 --max-steps 400

Danach auf denselben 20 Test-Clips wie vorher messen:
    python baseline.py --model models/whisper-small-spc-mini --n 20
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # fehlende MPS-Operationen laufen dann auf der CPU

import argparse
import io
import random
import re
import time
from pathlib import Path

import librosa
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from torch.utils.data import DataLoader
from transformers import WhisperForConditionalGeneration, WhisperProcessor

p = argparse.ArgumentParser()
p.add_argument("--model", default="openai/whisper-small")
p.add_argument("--dataset", default="i4ds/spc_r")
p.add_argument("--train-clips", type=int, default=40, help="Anzahl langer Clips aus dem Train-Split")
p.add_argument("--max-steps", type=int, default=60, help="Optimierungsschritte")
p.add_argument("--batch-size", type=int, default=2)
p.add_argument("--grad-accum", type=int, default=8, help="effektive Batchgrösse = batch-size * grad-accum")
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--out", default="models/whisper-small-spc-mini")
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Gerät: {device}")
random.seed(0)
torch.manual_seed(0)

# ---------------------------------------------------------------- 1. Daten vorbereiten
SR = 16000
MAX_SEG_S = 28.0  # Whisper sieht höchstens 30 s auf einmal


def to_sec(t):
    h, m, s = t.replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_srt(srt):
    """-> Liste von (start_s, end_s, text)"""
    out = []
    for m in re.finditer(r"\d+\s*\n(\d\d:\d\d:\d\d[,.]\d+)\s*-->\s*(\d\d:\d\d:\d\d[,.]\d+)\s*\n(.*?)(?=\n\s*\n|\Z)",
                         srt, flags=re.S):
        text = " ".join(m.group(3).split())
        if text:
            out.append((to_sec(m.group(1)), to_sec(m.group(2)), text))
    return out


def segments_from_clip(audio, srt):
    """Schneidet einen langen Clip anhand der Untertitel in Stücke von höchstens 28 s."""
    segs, cur = [], []
    for s, e, t in parse_srt(srt):
        if e - s > MAX_SEG_S:
            continue
        if cur and e - cur[0][0] > MAX_SEG_S:
            segs.append(cur)
            cur = []
        cur.append((s, e, t))
    if cur:
        segs.append(cur)
    result = []
    for g in segs:
        s, e = g[0][0], g[-1][1]
        chunk = audio[int(s * SR): int(e * SR)]
        text = " ".join(x[2] for x in g)
        if len(chunk) > SR and text:
            result.append((chunk, text))
    return result


# Die Trainingsstücke werden als WAV-Dateien auf die Festplatte geschrieben und erst beim
# Training einzeln geladen. So bleibt der Arbeitsspeicher klein, egal wie viele Clips.
cache = Path(f"data/train_cache_{args.train_clips}")
index = cache / "index.tsv"
data = []
if index.exists():
    for line in index.read_text(encoding="utf-8").splitlines():
        path, text = line.split("\t", 1)
        data.append((path, text))
    print(f"Zwischenspeicher gefunden: {len(data)} Trainingsstücke aus {cache}")
else:
    print(f"Lade {args.train_clips} Clips aus {args.dataset}[train] ...")
    cache.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(args.dataset, split="train", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    total_s = 0.0
    for i, ex in enumerate(ds):
        if i >= args.train_clips:
            break
        audio, _ = librosa.load(io.BytesIO(ex["audio"]["bytes"]), sr=SR)
        for j, (chunk, text) in enumerate(segments_from_clip(audio, ex["srt"])):
            path = str(cache / f"{i:05d}_{j:03d}.wav")
            sf.write(path, chunk, SR, subtype="PCM_16")
            data.append((path, text))
            total_s += len(chunk) / SR
        del audio
        if (i + 1) % 20 == 0:
            print(f"  {i + 1} Clips verarbeitet, {len(data)} Stücke", flush=True)
    index.write_text("\n".join(f"{p}\t{t}" for p, t in data), encoding="utf-8")
    print(f"{len(data)} Trainingsstücke, {total_s / 60:.0f} Minuten Audio, gespeichert in {cache}")
assert data, "Keine Trainingsstücke gefunden: stimmt die Spalte 'srt'?"

# ---------------------------------------------------------------- 2. Modell
processor = WhisperProcessor.from_pretrained(args.model, language="german", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(args.model)
model.config.use_cache = False          # beim Training nicht nötig, spart Speicher
model.gradient_checkpointing_enable()  # (Warnung zu 'deprecated' ist harmlos)   # tauscht etwas Rechenzeit gegen viel Speicher
model.to(device)
model.train()
start_id = model.config.decoder_start_token_id


def collate(batch):
    audios = [sf.read(p, dtype="float32")[0] for p, _ in batch]
    feats = processor.feature_extractor(audios, sampling_rate=SR, return_tensors="pt").input_features
    labels = [processor.tokenizer(t).input_ids[:440] for _, t in batch]
    n = max(len(l) for l in labels)
    lab = torch.full((len(labels), n), -100, dtype=torch.long)  # -100 = "hier keinen Fehler berechnen"
    for i, l in enumerate(labels):
        lab[i, :len(l)] = torch.tensor(l)
    if (lab[:, 0] == start_id).all():   # das Modell schiebt die Labels selbst um eins nach rechts
        lab = lab[:, 1:]
    return feats, lab


loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, collate_fn=collate)

# ---------------------------------------------------------------- 3. Training
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
warm = max(1, args.max_steps // 10)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min((s + 1) / warm, max(0.0, (args.max_steps - s) / max(1, args.max_steps - warm))))

step, micro, t0, run_loss = 0, 0, time.time(), 0.0
out = Path(args.out)
print(f"Start: {args.max_steps} Schritte, effektive Batchgrösse {args.batch_size * args.grad_accum}")
while step < args.max_steps:
    for feats, lab in loader:
        loss = model(input_features=feats.to(device), labels=lab.to(device)).loss
        (loss / args.grad_accum).backward()
        run_loss += loss.item()
        micro += 1
        if micro % args.grad_accum:
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        step += 1
        if step % 2 == 0 or step == 1:
            el = time.time() - t0
            print(f"Schritt {step}/{args.max_steps}  Loss {run_loss / args.grad_accum:.3f}  "
                  f"{el / 60:.1f} min vergangen, noch ca. {el / step * (args.max_steps - step) / 60:.0f} min", flush=True)
        run_loss = 0.0
        if step % 25 == 0 or step >= args.max_steps:
            model.save_pretrained(out)
            processor.save_pretrained(out)
        if step >= args.max_steps:
            break

model.config.use_cache = True
model.save_pretrained(out)
processor.save_pretrained(out)
print(f"\nFertig. Modell gespeichert in {out}")
print(f"Jetzt messen:  python baseline.py --model {out} --n 20")
