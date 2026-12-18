"""Erzeugt alle Texte für die Veröffentlichung aus config.json und den Ergebnis-CSVs.

Was es macht:
  1. liest config.json (Namen, Modellversion, Trainingsdetails, Pfade zu den Ergebnis-CSVs)
  2. rechnet aus den CSVs die Ergebnistabellen (gesamt und pro Kanton), gleich normalisiert wie eval_dialekt.py
  3. füllt die Vorlagen in release/templates/ aus und schreibt:
       release/out/model/README.md   -> Model Card fürs Hauptmodell (Hugging Face)
       release/out/ct2/README.md     -> Model Card für die schnelle faster-whisper-Version
       release/out/space/            -> kompletter Hugging Face Space (Web-App aus app/, Gradio-SDK mit ZeroGPU, README.md)
       README.md                     -> README dieses GitHub-Repositorys

Für ein neues Modell (z.B. Lauf 5): in config.json "modell" und "ergebnisse" anpassen, Skript nochmals starten.

Start (im Projektordner auf dem Mac, wo results/ liegt):
    python veroeffentlichung/release/build_release.py --projekt .
"""
import argparse
import csv
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import jiwer
import sacrebleu

HIER = Path(__file__).resolve().parent
REPO = HIER.parent

p = argparse.ArgumentParser()
p.add_argument("--config", default=str(HIER / "config.json"))
p.add_argument("--projekt", default=".", help="Ordner, in dem results/ liegt (Pfade in config.json sind relativ dazu)")
args = p.parse_args()

cfg = json.load(open(args.config, encoding="utf-8"))
root = Path(args.projekt)

KANTONE = {"AG": "Aargau", "AI": "Appenzell I.", "AR": "Appenzell A.", "BE": "Bern", "BL": "Basel-Land",
           "BS": "Basel-Stadt", "FR": "Freiburg", "GL": "Glarus", "GR": "Graubünden", "LU": "Luzern",
           "NW": "Nidwalden", "OW": "Obwalden", "SG": "St. Gallen", "SH": "Schaffhausen", "SO": "Solothurn",
           "SZ": "Schwyz", "TG": "Thurgau", "UR": "Uri", "VS": "Wallis", "ZG": "Zug", "ZH": "Zürich"}


def norm(s):
    """Gleich wie in eval_dialekt.py: Kleinbuchstaben, ohne Satzzeichen."""
    s = s.lower().replace("ß", "ss")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def score(refs, hyps):
    wer = jiwer.wer([norm(r) for r in refs], [norm(h) or "-" for h in hyps])
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    return wer, bleu


def dialekt(path):
    rows = list(csv.DictReader(open(root / path, encoding="utf-8")))
    rows = [r for r in rows if r.get("split", "test") == "test"]
    by = defaultdict(list)
    for r in rows:
        by[r["kanton"]].append(r)
    res = {k: score([r["referenz"] for r in rs], [r["modell"] for r in rs]) + (len(rs),) for k, rs in by.items()}
    res["ALLE"] = score([r["referenz"] for r in rows], [r["modell"] for r in rows]) + (len(rows),)
    return res, rows


erg = cfg["ergebnisse"]
basis, rows_b = dialekt(erg["dialekt_csv_basis"])
modell, rows_m = dialekt(erg["dialekt_csv_modell"])
assert [r["path"] for r in rows_b] == [r["path"] for r in rows_m], "Die beiden Dialekt-CSVs enthalten nicht dieselben Aufnahmen"

spc_rows = list(csv.DictReader(open(root / erg["spc_csv_modell"], encoding="utf-8")))
hyp_col = "whisper" if "whisper" in spc_rows[0] else "modell"
spc_wer, spc_bleu = score([r["referenz"] for r in spc_rows], [r[hyp_col] for r in spc_rows])
spc_b_wer, spc_b_bleu = erg["spc_basis_wer"], erg["spc_basis_bleu"]

n_dia = modell["ALLE"][2]
d_bw, d_bb = basis["ALLE"][:2]
d_mw, d_mb = modell["ALLE"][:2]

# Gesamtzahlen direkt aus dem Trainingslauf (wenn die Einzel-CSVs des Laufs fehlen).
# Die Kantonswerte kommen dann aus der CSV in dialekt_csv_modell (Lauf in "kantone_lauf").
ges = erg.get("gesamt")
kantone_lauf = erg.get("kantone_lauf")
if ges:
    d_mw, d_mb = ges["dialekt_wer"], ges["dialekt_bleu"]
    spc_wer, spc_bleu = ges["spc_wer"], ges.get("spc_bleu")


def rel(a, b):
    return f"−{100 * (a - b) / a:.0f} %"


def spc_zelle(w, b, fett=False):
    t = f"WER {w:.3f}" + (f" · BLEU {b:.1f}" if b is not None and spc_bleu is not None else "")
    return f"**{t}**" if fett else t


tab_de = (
    "| Testset | Whisper large-v3 (Original) | Dieses Modell | Fehler weniger |\n"
    "|---|---|---|---|\n"
    f"| Alle Dialektregionen (FHNW, {n_dia} Aufnahmen, 17 Kantone) | WER {d_bw:.3f} · BLEU {d_bb:.1f} | "
    f"**WER {d_mw:.3f} · BLEU {d_mb:.1f}** | {rel(d_bw, d_mw)} |\n"
    f"| Berner Grossrat (SPC_R-Test, {len(spc_rows)} Ausschnitte) | {spc_zelle(spc_b_wer, spc_b_bleu)} | "
    f"{spc_zelle(spc_wer, spc_bleu, True)} | {rel(spc_b_wer, spc_wer)} |"
)
tab_en = (
    "| Test set | Whisper large-v3 (original) | This model | Relative WER reduction |\n"
    "|---|---|---|---|\n"
    f"| All dialect regions (FHNW, {n_dia} recordings, 17 cantons) | WER {d_bw:.3f} · BLEU {d_bb:.1f} | "
    f"**WER {d_mw:.3f} · BLEU {d_mb:.1f}** | {rel(d_bw, d_mw)} |\n"
    f"| Bern parliament (SPC_R test, {len(spc_rows)} clips) | {spc_zelle(spc_b_wer, spc_b_bleu)} | "
    f"{spc_zelle(spc_wer, spc_bleu, True)} | {rel(spc_b_wer, spc_wer)} |"
)

kant = sorted((k for k in modell if len(k) == 2), key=lambda k: -basis[k][0])
spalte = kantone_lauf or "Dieses Modell"
zeilen = [f"| Kanton | Aufnahmen | Original | {spalte} | Fehler weniger |", "|---|---|---|---|---|"]
for k in kant:
    bw, mw, n = basis[k][0], modell[k][0], modell[k][2]
    zeilen.append(f"| {KANTONE.get(k, k)} ({k}) | {n} | {bw:.3f} | **{mw:.3f}** | {rel(bw, mw) if mw < bw else ('±0 %' if mw == bw else f'+{round((mw - bw) / bw * 100)} % (nur {n} Aufnahmen)')} |")
tab_kant = "\n".join(zeilen)

gross = [k for k in kant if modell[k][2] >= 40]
top = sorted(gross, key=lambda k: -(basis[k][0] - modell[k][0]) / basis[k][0])[:3]
top_kantone = ", ".join(f"{KANTONE[k]} {basis[k][0]:.3f} → {modell[k][0]:.3f}" for k in top)
if kantone_lauf:
    top_kantone += f" (Kantonswerte von {kantone_lauf})"

werte = {k: v for k, v in cfg.items() if isinstance(v, str)}
werte.update({k: str(v) for k, v in cfg["modell"].items()})
if kantone_lauf:
    kanton_titel_de = (f"**Dialekt-Testset nach Kanton** (WER, Original → {kantone_lauf}). Die Werte pro Kanton stammen von "
                       f"{kantone_lauf}, der direkten Vorgängerversion mit gleicher Methode und denselben öffentlichen Daten "
                       f"(gesamt WER {modell['ALLE'][0]:.3f}, diese Version {d_mw:.3f}):")
    kanton_titel_en = f"Per-canton WER in the German section above is from {kantone_lauf}, the direct predecessor with the same method and public data (overall WER {modell['ALLE'][0]:.3f}; this version {d_mw:.3f})."
else:
    kanton_titel_de = "**Dialekt-Testset nach Kanton** (WER, Original → dieses Modell):"
    kanton_titel_en = "The per-canton table above shows WER for each canton (original → this model)."
werte.update({"kanton_titel_de": kanton_titel_de, "kanton_titel_en": kanton_titel_en})
werte.update({"tab_gesamt_de": tab_de, "tab_gesamt_en": tab_en, "tab_kantone": tab_kant, "top_kantone": top_kantone})
if werte.get("zusatzdaten_de"):
    werte["zusatzdaten_de"] = ", " + werte["zusatzdaten_de"]
if werte.get("zusatzdaten_en"):
    werte["zusatzdaten_en"] = ", " + werte["zusatzdaten_en"]


def fuellen(text):
    out = re.sub(r"\{\{(\w+)\}\}", lambda m: werte[m.group(1)], text)  # KeyError = Platzhalter fehlt in config.json
    return out


def schreibe(vorlage, ziel):
    ziel.parent.mkdir(parents=True, exist_ok=True)
    ziel.write_text(fuellen(vorlage.read_text(encoding="utf-8")), encoding="utf-8")
    print("  geschrieben:", ziel.relative_to(REPO))


out = HIER / "out"
T = HIER / "templates"
print(f"Version: {cfg['modell']['version']}")
print(f"Dialekt-Test: {d_bw:.3f}/{d_bb:.1f} -> {d_mw:.3f}/{d_mb:.1f}   SPC_R: {spc_b_wer:.3f} -> {spc_wer:.3f}")
schreibe(T / "model_README.md", out / "model" / "README.md")
schreibe(T / "ct2_README.md", out / "ct2" / "README.md")
schreibe(T / "github_README.md", REPO / "README.md")

# Space = die Web-App aus app/ (Gradio-SDK mit ZeroGPU), mit dem Hauptmodell von Hugging Face
space = out / "space"
if space.exists():
    shutil.rmtree(space)
APP = REPO / "app"
space.mkdir(parents=True)
for f in ["engine.py", "server.py", "app_config.json", "wortliste.tsv"]:
    shutil.copy(APP / f, space / f)
for f in ["app.py", "requirements.txt"]:
    shutil.copy(APP / "space" / f, space / f)
shutil.copytree(APP / "static", space / "static", ignore=shutil.ignore_patterns(".*"))
shutil.copytree(APP / "examples", space / "examples")
app_py = (space / "app.py").read_text(encoding="utf-8")
(space / "app.py").write_text(app_py.replace("WenjaDebug/whisper-large-v3-schweizerdeutsch", f"{cfg['hf_user']}/{cfg['model_repo']}"), encoding="utf-8")
schreibe(T / "space_README.md", space / "README.md")
print("Fertig. Ergebnistabelle:\n")
print(tab_de)
