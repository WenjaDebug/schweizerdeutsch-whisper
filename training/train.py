"""Whisper auf Schweizerdeutsch weitertrainieren (voll oder mit LoRA).

Daten:
  * SPC_R (Berner Grossrat, i4ds/spc_r): lange Clips werden anhand der Untertitel in Stücke geschnitten.
  * --dialekt: Trainingsteil des FHNW-Dialekt-Testsets (data/dialekt_split.tsv, split == "train").
    Die Test-Personen werden nie geladen; das Skript prüft das mehrfach und bricht sonst ab.
    Die Aufteilung wird über eine Prüfsumme kontrolliert, damit alle Läufe denselben Test haben.
    --dialekt-repeat: Die Dialektdaten sind viel weniger als SPC_R und kommen deshalb mehrfach vor.
  * --eigene metadata.tsv: zusätzliche eigene Aufnahmen (Spalten wie die Aufnahme-App: datei, sprecher, text, teil).
    Genommen werden nur Zeilen mit teil == train; Testsätze und alle Personen aus --eigene-test-sprecher
    werden nie geladen. --eigene-repeat: so oft kommen sie pro Durchgang vor.
  * --extra datei.tsv (Spalten: pfad<TAB>text): weitere echt beschriftete Daten. Leer = nichts.

Training:
  * --lora: LoRA auf allen Attention- und MLP-Schichten (Standard r 64, alpha 16), am Schluss zusammengeführt.
    Ein grosses alpha/r-Verhältnis machte das Training in Vorversuchen instabil.
  * --aug: leichte Veränderungen nur beim Training (Tempo 0.9-1.1, leises Rauschen, Lautstärke).
  * Bester Zwischenstand = kleinster Mittelwert aus SPC_R- und Dialekt-Validierung
    (besser bei den Dialekten, ohne bei Berndeutsch schlechter zu werden).
  * --probe: Mini-Probelauf (wenige Daten, ein paar Schritte), nur um zu prüfen, dass alles läuft.

Welche Daten wofür:
    SPC_R Train-Split Clip 0 bis 29             -> Validierung
    SPC_R Train-Split Clip 30 bis 30+N-1        -> Training
    dialekt_split.tsv, train, Val-Personen      -> Dialekt-Validierung
    dialekt_split.tsv, train, übrige Personen   -> Training
    dialekt_split.tsv, test                     -> nur für evaluation/eval_dialekt.py, nie hier

Beispiel (das veröffentlichte Modell, Lauf 6, auf einer NVIDIA A40):
    python -u training/train.py --model openai/whisper-large-v3 --lora --train-clips 2000 --dialekt --aug \
        --split-file data/dialekt_split.tsv --eigene data/eigene_aufnahmen/metadata.tsv --eigene-repeat 6 \
        --max-steps 1600 --out models/large-v3-lauf6
Danach:
    python evaluation/eval_dialekt.py --model models/large-v3-lauf6/best --split-file data/dialekt_split.tsv --only test
    python evaluation/baseline.py --model models/large-v3-lauf6/best --n 100
"""
import os

# Hub-Kernels von transformers abschalten: sonst lädt transformers beim Wechsel Training/Messen
# fremden Code vom Hub ("kernels-community/activation") und Lauf 6 stürzte daran ab. Muss vor dem
# Import von transformers stehen.
os.environ["USE_HUB_KERNELS"] = "NO"

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import csv
import hashlib
import io
import json
import random
import re
import time
from pathlib import Path

import jiwer
import librosa
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from torch.utils.data import DataLoader
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()  # unterdrückt die vielen harmlosen Warnungen von generate()

CUDA = torch.cuda.is_available()
device = "cuda" if CUDA else "mps" if torch.backends.mps.is_available() else "cpu"

p = argparse.ArgumentParser()
p.add_argument("--model", default="openai/whisper-small")
p.add_argument("--dataset", default="i4ds/spc_r")
p.add_argument("--train-clips", type=int, default=200, help="Anzahl langer Clips fürs Training")
p.add_argument("--val-clips", type=int, default=30, help="Anzahl langer Clips für die Validierung")
p.add_argument("--max-steps", type=int, default=3000, help="Obergrenze; meist stoppt das frühe Stoppen vorher")
p.add_argument("--batch-size", type=int, default=16 if CUDA else 2)
p.add_argument("--grad-accum", type=int, default=1 if CUDA else 8, help="effektive Batchgrösse = batch-size * grad-accum")
p.add_argument("--lr", type=float, default=None, help="Standard: 1e-5 (volles Training) bzw. 1e-4 (LoRA)")
p.add_argument("--lora", action="store_true", help="nur LoRA-Zusatzgewichte trainieren (für large-v3)")
p.add_argument("--lora-r", type=int, default=64)
p.add_argument("--lora-alpha", type=int, default=16, help="Lauf 3/4 hatten 2*r; neu klein halten")
p.add_argument("--aug", action="store_true", help="Tempo/Rauschen/Lautstärke leicht verändern (nur Training)")
p.add_argument("--eigene", default="", help="metadata.tsv aus der Aufnahme-App (leer = keine)")
p.add_argument("--eigene-test-sprecher", default="", help="Kürzel, kommagetrennt, die nur zum Testen dienen")
p.add_argument("--eigene-repeat", type=int, default=4, help="so oft kommen die eigenen Aufnahmen pro Durchgang vor")
p.add_argument("--extra", default="", help="TSV pfad<TAB>text mit weiteren echt beschrifteten Daten (z. B. Kantonsrat)")
p.add_argument("--extra-repeat", type=int, default=1)
p.add_argument("--probe", action="store_true", help="Mini-Probelauf: winzige Datenmenge, wenige Schritte")
p.add_argument("--eval-every", type=int, default=200, help="alle so viele Schritte validieren")
p.add_argument("--patience", type=int, default=3, help="so viele Validierungen ohne Verbesserung -> Stopp")
p.add_argument("--workers", type=int, default=4 if CUDA else 0)
p.add_argument("--out", default="models/whisper-spc")
p.add_argument("--dialekt", action="store_true", help="Trainingsteil des Dialekt-Testsets dazunehmen")
p.add_argument("--split-file", default="data/dialekt_test/split.tsv")
p.add_argument("--dialekt-clips", default="data/dialekt_test/Clickworker_Test_Set/clips")
p.add_argument("--dialekt-repeat", type=int, default=3, help="so oft kommen die Dialektdaten pro Durchgang vor")
p.add_argument("--dialekt-val-share", type=float, default=0.15,
               help="Anteil Trainings-Personen pro Kanton, die nur zur Validierung dienen")
args = p.parse_args()
if args.lr is None:
    args.lr = 1e-4 if args.lora else 1e-5
if args.probe:  # alles klein, damit es auf einem Laptop in ein paar Minuten durchläuft
    args.train_clips, args.val_clips = min(args.train_clips, 3), min(args.val_clips, 2)
    args.max_steps, args.eval_every, args.batch_size, args.grad_accum = 6, 3, 2, 1
    print("PROBELAUF: nur ein paar Schritte, das Ergebnis ist bedeutungslos.")

print(f"Gerät: {device}" + (f" ({torch.cuda.get_device_name(0)})" if CUDA else ""))
random.seed(0)
torch.manual_seed(0)
amp_dtype = torch.bfloat16 if CUDA and torch.cuda.is_bf16_supported() else None

# ---------------------------------------------------------------- 1. Daten vorbereiten
SR = 16000
MAX_SEG_S = 28.0


def to_sec(t):
    h, m, s = t.replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_srt(srt):
    out = []
    for m in re.finditer(r"\d+\s*\n(\d\d:\d\d:\d\d[,.]\d+)\s*-->\s*(\d\d:\d\d:\d\d[,.]\d+)\s*\n(.*?)(?=\n\s*\n|\Z)",
                         srt, flags=re.S):
        text = " ".join(m.group(3).split())
        if text:
            out.append((to_sec(m.group(1)), to_sec(m.group(2)), text))
    return out


def segments_from_clip(audio, srt):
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


def build_cache(start, n, name):
    """Schneidet Clips [start, start+n) des Train-Splits in Stücke und legt sie als WAV ab."""
    cache = Path("data") / name
    index = cache / "index.tsv"
    if index.exists():
        data = [tuple(l.split("\t", 1)) for l in index.read_text(encoding="utf-8").splitlines()]
        print(f"Zwischenspeicher gefunden: {len(data)} Stücke in {cache}")
        return data
    print(f"Lade Clips {start} bis {start + n - 1} aus {args.dataset}[train] nach {cache} ...")
    cache.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(args.dataset, split="train", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    data, total_s, done = [], 0.0, 0
    for i, ex in enumerate(ds):
        if i < start:
            continue
        if i >= start + n:
            break
        audio, _ = librosa.load(io.BytesIO(ex["audio"]["bytes"]), sr=SR)
        for j, (chunk, text) in enumerate(segments_from_clip(audio, ex["srt"])):
            path = str(cache / f"{i:05d}_{j:03d}.wav")
            sf.write(path, chunk, SR, subtype="PCM_16")
            data.append((path, text))
            total_s += len(chunk) / SR
        done += 1
        if done % 50 == 0:
            print(f"  {done}/{n} Clips, {len(data)} Stücke, {total_s / 3600:.1f} h Audio", flush=True)
    index.write_text("\n".join(f"{p}\t{t}" for p, t in data), encoding="utf-8")
    print(f"{len(data)} Stücke, {total_s / 3600:.1f} Stunden Audio")
    return data


val_data = build_cache(0, args.val_clips, f"val_{args.val_clips}")
train_data = build_cache(args.val_clips, args.train_clips, f"train_{args.val_clips}_{args.train_clips}")
assert train_data and val_data, "Keine Stücke gefunden: stimmt die Spalte 'srt'?"

# Prüfsumme der festen Aufteilung. Stimmt sie nicht, ist es nicht dieselbe Datei.
SPLIT_SHA256 = "fd012b2131a7029809ab70c23f0435224a2336b11973ee72f5bc88ed52855423"


def load_dialekt():
    """Gibt (Training, Validierung) aus dem Trainingsteil zurück. Testteil wird nie angefasst."""
    sha = hashlib.sha256(Path(args.split_file).read_bytes()).hexdigest()
    if sha != SPLIT_SHA256:
        raise SystemExit(f"{args.split_file} ist nicht die feste Aufteilung (Prüfsumme {sha[:12]}...). Abbruch.")
    rows = list(csv.DictReader(open(args.split_file, encoding="utf-8"), delimiter="\t"))
    test_spk = {r["client_id"] for r in rows if r["split"] == "test"}
    test_paths = {r["path"] for r in rows if r["split"] == "test"}
    rows = [r for r in rows if r["split"] == "train"]  # ab hier existiert der Testteil nicht mehr
    assert not ({r["client_id"] for r in rows} & test_spk), "Person in Training und Test!"

    # Validierungs-Personen: pro Kanton fest ausgewählt (Kantone mit weniger als 3 Personen: keine)
    spk_by_acc = {}
    for r in rows:
        spk_by_acc.setdefault(r["accent"], set()).add(r["client_id"])
    rng = random.Random(42)
    val_spk = set()
    for a in sorted(spk_by_acc):
        spk = sorted(spk_by_acc[a], key=int)
        if len(spk) >= 3:
            rng.shuffle(spk)
            val_spk.update(spk[:max(1, round(len(spk) * args.dialekt_val_share))])

    cache = Path("data") / "dialekt_train_wav"
    cache.mkdir(parents=True, exist_ok=True)
    tr, va, secs = [], [], 0.0
    for i, r in enumerate(rows):
        assert r["path"] not in test_paths and r["client_id"] not in test_spk
        wav = cache / (Path(r["path"]).stem + ".wav")
        if not wav.exists():  # einmal nach 16 kHz WAV umwandeln, danach geht das Laden schnell
            a, _ = librosa.load(Path(args.dialekt_clips) / r["path"], sr=SR)
            sf.write(str(wav), a, SR, subtype="PCM_16")
        secs += sf.info(str(wav)).duration
        (va if r["client_id"] in val_spk else tr).append((str(wav), r["sentence"]))
        if (i + 1) % 500 == 0:
            print(f"  Dialekt: {i + 1}/{len(rows)} Aufnahmen vorbereitet", flush=True)
    n_tr_spk = len({r["client_id"] for r in rows}) - len(val_spk)
    print(f"Dialekt-Trainingsteil: {len(rows)} Aufnahmen, {secs / 3600:.1f} h. "
          f"Training {len(tr)} ({n_tr_spk} Personen), Validierung {len(va)} ({len(val_spk)} Personen). "
          f"Testteil ({len(test_spk)} Personen) nicht geladen.")
    return tr, va


dval_data = []
if args.dialekt:
    dtrain, dval_data = load_dialekt()
    train_data = train_data + dtrain * args.dialekt_repeat
    print(f"Training gemischt: {len(train_data)} Stücke, davon {len(dtrain) * args.dialekt_repeat} Dialekt "
          f"({args.dialekt_repeat}x {len(dtrain)})")

def satz_ist_test(satz_id):
    """Gleiche Regel wie in der Aufnahme-App: Nummer endet auf 0 oder 5 -> Test. Freie Sätze -> Training."""
    if satz_id.startswith("frei"):
        return False
    m = re.search(r"(\d+)$", satz_id)
    return bool(m) and int(m.group(1)) % 5 == 0


def load_eigene():
    meta = Path(args.eigene)
    test_spk = {s.strip().lower() for s in args.eigene_test_sprecher.split(",") if s.strip()}
    rows = list(csv.DictReader(open(meta, encoding="utf-8"), delimiter="\t"))
    alle_spk = {r["sprecher"] for r in rows}
    unbekannt = test_spk - alle_spk
    if unbekannt:
        raise SystemExit(f"--eigene-test-sprecher {sorted(unbekannt)} kommt in {meta} nicht vor. Tippfehler?")
    out, secs, n_test = [], 0.0, 0
    for r in rows:
        if r["teil"] != "train" or satz_ist_test(r["satz_id"]) or r["sprecher"] in test_spk:
            n_test += 1
            continue  # Testsätze und Test-Personen werden hier nie geladen
        assert r["teil"] == "train" and not satz_ist_test(r["satz_id"]) and r["sprecher"] not in test_spk
        wav = meta.parent / r["datei"]
        if not wav.exists():
            raise SystemExit(f"Aufnahme fehlt: {wav}. Ist der ganze Ordner eigene_aufnahmen hochgeladen?")
        out.append((str(wav), r["text"]))
        secs += float(r["dauer_s"])
    spk = sorted({r["sprecher"] for r in rows if r["sprecher"] not in test_spk})
    print(f"Eigene Aufnahmen: {len(out)} fürs Training ({secs / 60:.1f} min, Personen: {', '.join(spk)}), "
          f"{n_test} gesperrt (Testsätze oder Test-Personen {sorted(test_spk) or '-'})")
    return out


if args.eigene:
    etrain = load_eigene()
    train_data = train_data + etrain * args.eigene_repeat
    print(f"Training mit eigenen Aufnahmen: {len(train_data)} Stücke ({args.eigene_repeat}x {len(etrain)})")

if args.extra:
    xf = Path(args.extra)
    extra = []
    for line in open(xf, encoding="utf-8"):
        if "\t" in line:
            pth, txt = line.rstrip("\n").split("\t", 1)
            pth = pth if os.path.isabs(pth) else str(xf.parent / pth)
            if txt.strip() and pth.endswith(".wav"):
                extra.append((pth, txt.strip()))
    missing = [x for x, _ in extra if not os.path.exists(x)]
    if missing:
        raise SystemExit(f"{len(missing)} Dateien aus {xf} fehlen, z. B. {missing[0]}")
    secs = sum(sf.info(x).duration for x, _ in extra)
    train_data = train_data + extra * args.extra_repeat
    print(f"Extra-Daten {xf}: {len(extra)} Stücke, {secs / 3600:.1f} h ({args.extra_repeat}x)")

if args.probe:
    random.Random(1).shuffle(train_data)
    train_data, val_data, dval_data = train_data[:24], val_data[:4], dval_data[:4]
    if args.eigene:  # sicherstellen, dass im Probelauf auch eigene Aufnahmen durchlaufen
        train_data = etrain[:8] + train_data[:16]

# ---------------------------------------------------------------- 2. Modell
processor = WhisperProcessor.from_pretrained(args.model, language="german", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(args.model)
model.config.use_cache = False
model.generation_config.forced_decoder_ids = None  # Sprache/Aufgabe geben wir bei generate() direkt an
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
peft_model = None
if args.lora:
    from peft import LoraConfig, get_peft_model

    model.enable_input_require_grads()  # nötig, damit Gradient-Checkpointing mit eingefrorenen Gewichten klappt
    print(f"LoRA: Rang {args.lora_r}, alpha {args.lora_alpha} (Verhältnis {args.lora_alpha / args.lora_r:.2f})")
    cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
                     target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])
    peft_model = get_peft_model(model, cfg)
    peft_model.print_trainable_parameters()
    model = peft_model.get_base_model()  # dasselbe Modell, jetzt mit eingebauten LoRA-Schichten
model.to(device)
start_id = model.config.decoder_start_token_id


import numpy as np


def augment(a):
    """Leichte zufällige Veränderung einer Aufnahme (nur fürs Training)."""
    if random.random() < 0.4:  # Tempo 0.9-1.1 (verändert auch die Tonhöhe leicht, wie bei Kaldi-Speed-Perturbation)
        f = random.uniform(0.9, 1.1)
        n = int(len(a) / f)
        a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)
    if random.random() < 0.4:  # leises Rauschen, Abstand 15-35 dB zur Sprache
        snr = random.uniform(15, 35)
        p_sig = float(np.mean(a ** 2)) + 1e-10
        a = a + np.random.randn(len(a)).astype(np.float32) * np.sqrt(p_sig / 10 ** (snr / 10))
    if random.random() < 0.5:  # Lautstärke +-6 dB
        a = a * 10 ** (random.uniform(-6, 6) / 20)
    return np.clip(a, -1, 1).astype(np.float32)


def collate_train(batch):
    return collate(batch, aug=args.aug)


def collate(batch, aug=False):
    audios = [sf.read(p, dtype="float32")[0] for p, _ in batch]
    audios = [a.mean(axis=1) if a.ndim == 2 else a for a in audios]
    if aug:
        audios = [augment(a) for a in audios]
    audios = [a[:SR * 30] for a in audios]  # Whisper sieht höchstens 30 s
    feats = processor.feature_extractor(audios, sampling_rate=SR, return_tensors="pt").input_features
    labels = [processor.tokenizer(t).input_ids[:440] for _, t in batch]
    n = max(len(l) for l in labels)
    lab = torch.full((len(labels), n), -100, dtype=torch.long)
    for i, l in enumerate(labels):
        lab[i, :len(l)] = torch.tensor(l)
    if (lab[:, 0] == start_id).all():
        lab = lab[:, 1:]
    return feats, lab, [t for _, t in batch]


def norm(s):
    s = s.lower().replace("ß", "ss")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@torch.no_grad()
def validate(data):
    """Transkribiert alle Stücke in data und gibt die WER zurück."""
    model.eval()
    model.config.use_cache = True
    refs, hyps = [], []
    vl = DataLoader(data, batch_size=8 if CUDA else 4, collate_fn=collate,
                    num_workers=args.workers)
    for feats, _, texts in vl:
        feats = feats.to(device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            ids = model.generate(input_features=feats, language="german", task="transcribe",
                                 max_new_tokens=220, num_beams=1)  # schnell und speichersparend
        hyps += processor.batch_decode(ids, skip_special_tokens=True)
        refs += texts
    model.train()
    model.config.use_cache = False
    R, H = [norm(r) for r in refs], [norm(h) for h in hyps]
    keep = [i for i, r in enumerate(R) if r]
    return jiwer.wer([R[i] for i in keep], [H[i] for i in keep]), list(zip(refs, hyps))[:3]


def save_best():
    best_dir = Path(args.out) / "best"
    if peft_model is not None:
        # nur die kleinen LoRA-Gewichte sichern; eingerechnet wird ganz am Schluss
        peft_model.save_pretrained(Path(args.out) / "best_lora")
    else:
        model.config.use_cache = True   # beim Transkribieren später wieder schnell
        model.save_pretrained(best_dir)
        processor.save_pretrained(best_dir)
        model.config.use_cache = False


# ---------------------------------------------------------------- 3. Training
loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate_train,
                    num_workers=args.workers, drop_last=True, persistent_workers=args.workers > 0)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
warm = max(1, min(200, args.max_steps // 10))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min((s + 1) / warm, max(0.0, (args.max_steps - s) / max(1, args.max_steps - warm))))

eff = args.batch_size * args.grad_accum
print(f"\n{len(train_data)} Trainingsstücke, {len(val_data)} Validierungsstücke")
print(f"Effektive Batchgrösse {eff}, 1 Durchgang (Epoche) = {len(train_data) // eff} Schritte, "
      f"Lernrate {args.lr}, LoRA {'ja' if args.lora else 'nein'}, Augmentation {'ja' if args.aug else 'nein'}")

def validate_all():
    """SPC_R-WER, Dialekt-WER und die Zahl, nach der wir den besten Stand wählen."""
    w_spc, ex = validate(val_data)
    if not dval_data:
        return w_spc, None, w_spc, ex
    w_d, ex_d = validate(dval_data)
    return w_spc, w_d, (w_spc + w_d) / 2, ex + ex_d


def fmt(w_spc, w_d):
    return f"SPC_R {w_spc:.3f}" + (f" | Dialekt {w_d:.3f} | Mittel {(w_spc + w_d) / 2:.3f}" if w_d is not None else "")


if dval_data:
    print(f"Dialekt-Validierung: {len(dval_data)} Aufnahmen")
t0 = time.time()
s0, d0, wer0, _ = validate_all()
print(f"Validierungs-WER vor dem Training: {fmt(s0, d0)}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
best_wer, best_step, bad = wer0, 0, 0
history = [{"step": 0, "val_wer": wer0, "val_spc": s0, "val_dialekt": d0}]
Path(args.out).mkdir(parents=True, exist_ok=True)

step, micro, run_loss, stop = 0, 0, 0.0, False
t0 = time.time()
model.train()
while not stop:
    for feats, lab, _ in loader:
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            loss = model(input_features=feats.to(device), labels=lab.to(device)).loss
        (loss / args.grad_accum).backward()
        run_loss += loss.item()
        micro += 1
        if micro % args.grad_accum:
            continue
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 20 == 0 or step == 1:
            el = time.time() - t0
            print(f"Schritt {step}/{args.max_steps}  Loss {run_loss / args.grad_accum:.3f}  "
                  f"{el / 60:.1f} min, {el / step:.2f} s/Schritt", flush=True)
        run_loss = 0.0

        if step % args.eval_every == 0 or step >= args.max_steps:
            ws, wd, w, examples = validate_all()
            history.append({"step": step, "val_wer": w, "val_spc": ws, "val_dialekt": wd,
                            "train_loss_last": loss.item()})
            mark = ""
            if w < best_wer or (args.probe and best_step == 0):  # Probelauf: Speichern/Einrechnen mittesten
                best_wer, best_step, bad = w, step, 0
                save_best()
                mark = "  <- neuer Bestwert, gespeichert"
            else:
                bad += 1
                mark = f"  (keine Verbesserung, {bad}/{args.patience})"
            print(f"== Validierung Schritt {step}: {fmt(ws, wd)}  (bester: {best_wer:.3f} bei Schritt {best_step}){mark}",
                  flush=True)
            for r, h in examples[:1] + examples[3:4]:
                print(f"   Referenz: {r[:120]}\n   Modell:   {h[:120]}")
            (Path(args.out) / "history.json").write_text(json.dumps(history, indent=1))
            if bad >= args.patience:
                print("Frühes Stoppen: das Modell wird auf der Validierung nicht mehr besser.")
                stop = True
        if stop or step >= args.max_steps:
            stop = True
            break

# ---------------------------------------------------------------- 4. Bestes Modell sichern
best_dir = Path(args.out) / "best"
if best_step == 0:
    print("\nAchtung: Kein Zwischenstand war besser als das Ausgangsmodell. Es wird das Ausgangsmodell gespeichert.")
    WhisperForConditionalGeneration.from_pretrained(args.model).save_pretrained(best_dir)
    processor.save_pretrained(best_dir)
elif peft_model is not None:
    from peft import PeftModel

    print("\nRechne die besten LoRA-Gewichte ins Modell ein ...")
    base = WhisperForConditionalGeneration.from_pretrained(args.model)
    merged = PeftModel.from_pretrained(base, Path(args.out) / "best_lora").merge_and_unload()
    merged.generation_config.forced_decoder_ids = None
    merged.save_pretrained(best_dir)
    processor.save_pretrained(best_dir)

print(f"\nFertig nach {(time.time() - t0) / 60:.0f} min. Beste Validierungs-WER {best_wer:.3f} "
      f"(vorher {wer0:.3f}) bei Schritt {best_step}.")
print(f"Bestes Modell: {best_dir}")
print(f"Jetzt messen:  python -u baseline.py --model {best_dir} --n 100")
if args.dialekt:
    print(f"        und:  python -u eval_dialekt.py --model {best_dir} --only test")
if args.eigene:
    print(f"        und:  python -u eval_eigene.py --model {best_dir} --test-sprecher {args.eigene_test_sprecher or '...'}")
