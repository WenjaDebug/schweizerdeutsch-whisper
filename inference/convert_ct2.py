"""Wandelt unser Hugging-Face-Modell in das schnelle CTranslate2-Format um (für faster-whisper).

Das Original bleibt unverändert (das brauchen wir weiter zum Trainieren).
Es entsteht ein neuer Ordner daneben, z.B. models/large-v3-spc-dialekt-ct2-int8.

Beispiele:
  python convert_ct2.py                                   # int8 (ca. 1.6 GB, empfohlen)
  python convert_ct2.py --quant float16                   # float16 (ca. 3.1 GB)
  python convert_ct2.py --model models/large-v3-spc-2000  # anderes Modell
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--model", default="models/large-v3-spc-dialekt")
p.add_argument("--quant", choices=["int8", "float16"], default="int8")
p.add_argument("--out", default="", help="Zielordner (Standard: <model>-ct2-<quant>)")
args = p.parse_args()

src = Path(args.model)
if (src / "best").is_dir() and not (src / "config.json").exists():
    src = src / "best"
if not (src / "config.json").exists():
    sys.exit(f"Kein Modell in {src} gefunden (config.json fehlt).")
out = Path(args.out or f"{args.model.rstrip('/')}-ct2-{args.quant}")
if out.exists():
    sys.exit(f"{out} gibt es schon. Nichts überschrieben. Zum Neu-Erzeugen den Ordner zuerst selbst löschen.")

conv = shutil.which("ct2-transformers-converter")
if not conv:
    sys.exit("ct2-transformers-converter fehlt. Zuerst: pip install faster-whisper ctranslate2")

copy = [f for f in ("tokenizer.json",) if (src / f).exists()]
cmd = [conv, "--model", str(src), "--output_dir", str(out), "--quantization", args.quant,
       "--low_cpu_mem_usage"]
if copy:
    cmd += ["--copy_files", *copy]
print("Starte:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)

# faster-whisper liest die Audio-Einstellungen (z.B. 128 Mel-Bänder bei large-v3)
# aus preprocessor_config.json. Neuere transformers speichern sie in processor_config.json.
pre = src / "preprocessor_config.json"
if pre.exists():
    shutil.copy(pre, out / "preprocessor_config.json")
else:
    pc = src / "processor_config.json"
    fe = json.load(open(pc)).get("feature_extractor") if pc.exists() else None
    if not fe:
        sys.exit("Weder preprocessor_config.json noch processor_config.json mit feature_extractor gefunden.")
    json.dump(fe, open(out / "preprocessor_config.json", "w"), indent=2)
n_mels = json.load(open(out / "preprocessor_config.json")).get("feature_size")
print(f"preprocessor_config.json geschrieben (Mel-Bänder: {n_mels})")

size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9
print(f"\nFertig: {out}  ({size:.2f} GB)")
print(f"Nächster Schritt: python bench.py --ct2 {out}")
