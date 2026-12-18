"""Schreibt die Ergebnisse pro Kanton aus den Ergebnis-CSVs in app_config.json (für die Grafik in der App).

Nach einem neuen Lauf (z.B. Lauf 5), im Projektordner:
    python app/update_stats.py --modell results/dialekt_large-v3-lauf5_best_test.csv --version "Lauf 5, November 2026"

--basis ist das Original-Whisper (bleibt gleich). Gleiche Rechnung wie eval_dialekt.py / build_release.py:
Kleinbuchstaben, ohne Satzzeichen, WER über alle Aufnahmen eines Kantons.
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import jiwer

HIER = Path(__file__).resolve().parent
KANTONE = {"AG": "Aargau", "AI": "Appenzell I.", "AR": "Appenzell A.", "BE": "Bern", "BL": "Basel-Land",
           "BS": "Basel-Stadt", "FR": "Freiburg", "GL": "Glarus", "GR": "Graubünden", "LU": "Luzern",
           "NW": "Nidwalden", "OW": "Obwalden", "SG": "St. Gallen", "SH": "Schaffhausen", "SO": "Solothurn",
           "SZ": "Schwyz", "TG": "Thurgau", "UR": "Uri", "VS": "Wallis", "ZG": "Zug", "ZH": "Zürich"}

p = argparse.ArgumentParser()
p.add_argument("--basis", default="results/dialekt_whisper-large-v3_test.csv")
p.add_argument("--modell", default="results/dialekt_large-v3-spc-dialekt_best_test.csv")
p.add_argument("--version", default=None, help='z.B. "Lauf 5, November 2026"')
p.add_argument("--config", default=str(HIER / "app_config.json"))
args = p.parse_args()


def norm(s):
    s = s.lower().replace("ß", "ss")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def lesen(path):
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r.get("split", "test") == "test"]
    by = defaultdict(list)
    for r in rows:
        by[r["kanton"]].append(r)
    wer = lambda rs: jiwer.wer([norm(r["referenz"]) for r in rs], [norm(r["modell"]) or "-" for r in rs])
    return {k: (wer(rs), len(rs)) for k, rs in by.items()}, wer(rows), len(rows)


b, b_all, n_b = lesen(args.basis)
m, m_all, n_m = lesen(args.modell)
assert n_b == n_m, "Die beiden CSVs haben nicht gleich viele Test-Aufnahmen"

cfg = json.load(open(args.config, encoding="utf-8"))
cfg["kantone"] = sorted(
    [{"kt": k, "name": KANTONE.get(k, k), "n": m[k][1], "basis": round(b[k][0], 3), "modell": round(m[k][0], 3)}
     for k in m if k in b],
    key=lambda x: x["basis"], reverse=True)
cfg["ergebnisse"][0]["basis"] = round(b_all, 3)
cfg["ergebnisse"][0]["modell"] = round(m_all, 3)
if args.version:
    cfg["modell_version"] = args.version
json.dump(cfg, open(args.config, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"Gesamt: Whisper {b_all:.3f} -> Modell {m_all:.3f} ({n_m} Aufnahmen, {len(cfg['kantone'])} Kantone)")
for k in cfg["kantone"]:
    print(f"  {k['kt']}  {k['basis']:.3f} -> {k['modell']:.3f}  (n={k['n']})")
