"""Vergleicht Geschwindigkeit und Genauigkeit: bisheriges Modell (transformers) gegen faster-whisper.

Nimmt die ersten N Aufnahmen aus dem Dialekt-TESTteil (nie trainiert) und transkribiert
sie nacheinander (immer nur eine, damit der Mac nicht überlastet).

Beispiele:
  python bench.py --ct2 models/large-v3-spc-dialekt-ct2-int8
  python bench.py --ct2 models/large-v3-spc-dialekt-ct2-int8 --skip-hf     # nur die schnelle Version
  python bench.py --ct2 ... --n 20                                         # kürzerer Test

Ausgabe pro Variante: Rechenzeit pro Sekunde Audio (kleiner = schneller), WER, BLEU.
Faktor 0.68 heisst z.B.: 37 s Audio brauchen 25 s.
"""
import argparse
import csv
import re
import time
from pathlib import Path

import jiwer
import librosa
import sacrebleu

p = argparse.ArgumentParser()
p.add_argument("--hf", default="models/large-v3-spc-dialekt", help="bisheriges Modell (transformers)")
p.add_argument("--ct2", required=True, help="umgewandeltes Modell (von convert_ct2.py)")
p.add_argument("--n", type=int, default=50)
p.add_argument("--split-file", default="data/dialekt_test/split.tsv")
p.add_argument("--clips", default="data/dialekt_test/Clickworker_Test_Set/clips")
p.add_argument("--device", default="cpu", help="faster-whisper: cpu oder mps (Mac-Grafik, experimentell)")
p.add_argument("--compute-type", default="int8", help="faster-whisper: int8, int8_float32, float32 ...")
p.add_argument("--threads", type=int, default=4, help="CPU-Kerne für faster-whisper")
p.add_argument("--beam", type=int, default=1, help="1 = gleich wie bisher (greedy)")
p.add_argument("--skip-hf", action="store_true")
args = p.parse_args()

rows = [r for r in csv.DictReader(open(args.split_file, encoding="utf-8"), delimiter="\t")
        if r["split"] == "test"][:args.n]
audio = [librosa.load(Path(args.clips) / r["path"], sr=16000)[0] for r in rows]
secs = sum(len(a) for a in audio) / 16000
print(f"{len(rows)} Test-Aufnahmen, zusammen {secs:.0f} s Audio\n", flush=True)


def norm(s):
    s = s.lower().replace("ß", "ss")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def report(name, hyps, took):
    wer = jiwer.wer([norm(r["sentence"]) for r in rows], [norm(h) for h in hyps])
    bleu = sacrebleu.corpus_bleu(hyps, [[r["sentence"] for r in rows]]).score
    line = f"{name:28s} Faktor {took / secs:.2f}  ({took:.0f} s)   WER {wer:.3f}   BLEU {bleu:.1f}"
    print("== " + line, flush=True)
    return line


def run(name, fn, warm):
    fn(warm)  # erste Aufnahme einmal vorab (Laden/Aufwärmen zählt nicht)
    t0 = time.time()
    hyps = []
    for i, a in enumerate(audio):
        hyps.append(fn(a).strip())
        if (i + 1) % 10 == 0:
            print(f"  {name}: {i + 1}/{len(audio)}", flush=True)
    return report(name, hyps, time.time() - t0), hyps


results = []
hf_hyps = None
if not args.skip_hf:
    import torch
    from transformers import pipeline
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    asr = pipeline("automatic-speech-recognition", model=args.hf, device=dev,
                   dtype=torch.float16 if dev != "cpu" else torch.float32)
    gk = {"language": "german", "task": "transcribe", "max_new_tokens": 200}
    line, hf_hyps = run(f"transformers ({dev})",
                        lambda a: asr({"raw": a, "sampling_rate": 16000}, generate_kwargs=gk)["text"],
                        audio[0])
    results.append(line)
    del asr
    if dev == "mps":
        torch.mps.empty_cache()

from faster_whisper import WhisperModel
import ctranslate2
print(f"ctranslate2 {ctranslate2.__version__}, MPS-Geräte: {getattr(ctranslate2, 'mps_device_count', lambda: 0)()}, "
      f"Rechenarten auf {args.device}: {sorted(ctranslate2.get_supported_compute_types(args.device))}", flush=True)
fw = WhisperModel(args.ct2, device=args.device, compute_type=args.compute_type, cpu_threads=args.threads)


def fw_one(a):
    segs, _ = fw.transcribe(a, language="de", task="transcribe", beam_size=args.beam,
                            without_timestamps=True, condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segs)


line, fw_hyps = run(f"faster-whisper ({args.device} {args.compute_type})", fw_one, audio[0])
results.append(line)

print("\n===== Zusammenfassung =====")
for l in results:
    print(l)
if hf_hyps:
    same = sum(norm(a) == norm(b) for a, b in zip(hf_hyps, fw_hyps))
    print(f"Gleicher Text bei {same}/{len(rows)} Aufnahmen")
    for r, a, b in list((r, a, b) for r, a, b in zip(rows, hf_hyps, fw_hyps) if norm(a) != norm(b))[:5]:
        print(f"  Ref: {r['sentence']}\n  alt: {a}\n  neu: {b}\n")
