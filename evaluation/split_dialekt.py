"""Teilt das FHNW-Dialekt-Testset EINMAL fest in Training und Test auf, getrennt nach Sprechern.

Regeln:
- Jede Person landet komplett in genau einem Teil (nie in beiden).
- Pro Kanton gehen etwa 50 % der Personen in den Test, mindestens 1 Person.
- Kantone mit nur 1 Person gehen ganz in den Test (damit wir sie wenigstens messen).
- Fester Zufallswert (seed 42) -> das Ergebnis ist immer gleich.
- Die Aufteilung wird in split.tsv gespeichert. Wenn die Datei schon existiert,
  bricht das Skript ab, damit sie nie aus Versehen geändert wird.

Start (im Projektordner):
    python split_dialekt.py
"""
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

D = Path("data/dialekt_test/Clickworker_Test_Set")
OUT = Path("data/dialekt_test/split.tsv")
TEST_SHARE = 0.5

if OUT.exists():
    sys.exit(f"{OUT} gibt es schon. Die Aufteilung wird absichtlich nie neu gemacht.")

rows = list(csv.DictReader(open(D / "all.tsv", encoding="utf-8"), delimiter="\t"))

# Hauptkanton pro Person (ein paar Personen haben mehrere Einträge)
acc = defaultdict(Counter)
for r in rows:
    acc[r["client_id"]][r["accent"]] += 1
spk_acc = {s: c.most_common(1)[0][0] for s, c in acc.items()}

by_acc = defaultdict(list)
for s, a in spk_acc.items():
    by_acc[a].append(s)

rng = random.Random(42)
test_spk = set()
for a in sorted(by_acc):
    spk = sorted(by_acc[a], key=int)
    rng.shuffle(spk)
    n = len(spk) if len(spk) == 1 else max(1, round(len(spk) * TEST_SHARE))
    test_spk.update(spk[:n])

with open(OUT, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["path", "client_id", "accent", "split", "sentence"])
    for r in rows:
        w.writerow([r["path"], r["client_id"], r["accent"],
                    "test" if r["client_id"] in test_spk else "train", r["sentence"]])

# Kontrolle
n_utt = Counter("test" if r["client_id"] in test_spk else "train" for r in rows)
print(f"Personen: {len(spk_acc)}, davon Test {len(test_spk)}, Training {len(spk_acc) - len(test_spk)}")
print(f"Aufnahmen: Test {n_utt['test']}, Training {n_utt['train']}")
print("Pro Kanton (Personen Test / Training):")
for a in sorted(by_acc, key=lambda a: -len(by_acc[a])):
    t = sum(s in test_spk for s in by_acc[a])
    print(f"  {a}: {t} / {len(by_acc[a]) - t}")
train_spk = {r["client_id"] for r in rows if r["client_id"] not in test_spk}
assert not (train_spk & test_spk), "Fehler: eine Person ist in beiden Teilen!"
print(f"Gespeichert: {OUT}  (Überschneidung der Personen: 0)")
