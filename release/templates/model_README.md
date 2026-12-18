---
language:
  - gsw
  - de
license: {{lizenz}}
base_model: openai/whisper-large-v3
base_model_relation: finetune
pipeline_tag: automatic-speech-recognition
library_name: transformers
datasets:
  - i4ds/spc_r
tags:
  - whisper
  - swiss-german
  - schweizerdeutsch
  - lora
metrics:
  - wer
  - bleu
---

# Whisper large-v3 Schweizerdeutsch → Hochdeutsch

*English version below.*

Dieses Modell hört **Schweizerdeutsch** und schreibt **hochdeutschen Text**. Es ist eine Weiterentwicklung
(Fine-Tuning mit LoRA) von [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3),
trainiert mit frei lizenzierten Daten aus Parlamentsdebatten und aus allen Dialektregionen der Deutschschweiz.

- **Version:** {{version}}
- **Demo zum Ausprobieren:** [{{hf_user}}/{{space_repo}}](https://huggingface.co/spaces/{{hf_user}}/{{space_repo}})
- **Schnelle Version (faster-whisper / CTranslate2, int8):** [{{hf_user}}/{{ct2_repo}}](https://huggingface.co/{{hf_user}}/{{ct2_repo}})
- **Code (Training, Auswertung, Demo):** {{github_url}}

## Ergebnisse

WER = Wortfehlerrate (tiefer ist besser), BLEU = Übereinstimmung mit dem Referenztext (höher ist besser).
Verglichen wird immer mit dem unveränderten Whisper large-v3 auf genau denselben Aufnahmen.

{{tab_gesamt_de}}

{{kanton_titel_de}}

{{tab_kantone}}

Kantone mit nur 10 Aufnahmen (SH, NW) sind statistisch kaum aussagekräftig.

## Benutzung

Mit 🤗 transformers:

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="{{hf_user}}/{{model_repo}}", chunk_length_s=30)
out = asr("aufnahme.wav", generate_kwargs={"language": "german", "task": "transcribe"})
print(out["text"])
```

Etwa doppelt so schnell, auch auf der CPU, mit faster-whisper:

```python
from faster_whisper import WhisperModel

model = WhisperModel("{{hf_user}}/{{ct2_repo}}", device="cpu", compute_type="int8")
segments, _ = model.transcribe("aufnahme.wav", language="de", beam_size=1, condition_on_previous_text=False)
print(" ".join(s.text.strip() for s in segments))
```

## Training

| | |
|---|---|
| Basismodell | openai/whisper-large-v3 (1.5 Mrd. Parameter) |
| Methode | LoRA (r={{lora_r}}, alpha={{lora_alpha}}, alle Attention- und MLP-Schichten), danach zusammengeführt |
| Trainierte Parameter | 57.7 Mio. (3.6 %) |
| Daten | SPC_R ({{spc_stunden}} h, Berner Grossrat) + Trainingsteil des FHNW-Dialekt-Testsets ({{dialekt_aufnahmen}} Aufnahmen von {{dialekt_personen}} Personen, {{dialekt_stunden}} h, {{dialekt_wiederholung}}x gewichtet){{zusatzdaten_de}} |
| Lernrate / Batch | {{lernrate}} / {{batch}} |
| Bester Stand | Schritt {{bester_schritt}} von 1600 (ausgewählt nach Validierung) |
| Hardware | {{gpu}} |

Das FHNW-Dialekt-Testset wurde **nach Personen** aufgeteilt: Die Personen im Testteil
kommen im Training nie vor. Die Aufteilung liegt im Code-Repository (`data/dialekt_split.tsv`).

## Grenzen

- **Ausgabe ist Hochdeutsch, keine Dialekt-Schreibweise.** Das Modell übersetzt beim Schreiben, z.B. Perfekt
  («er isch ufgwachse») oft ins Präteritum («er wuchs auf»), so wie in den Referenztexten.
  Ein Teil der Verbesserung im Dialekt-Test kommt genau daher: Das Modell hat diesen Schreibstil gelernt.
  Das originale Whisper schreibt oft eine ebenfalls korrekte, aber anders formulierte Übersetzung.
- **Wenig Trainingsdaten für manche Regionen.** Die Parlamentsdaten sind fast nur Berndeutsch; Wallis,
  Freiburg, Thurgau und Solothurn bleiben am schwierigsten.
- **Testsets sind klein bzw. nah am Training.** Der SPC_R-Test umfasst 100 Ausschnitte aus derselben Quelle
  (Berner Grossrat) wie das Training; das Dialekt-Testset besteht aus vorgelesenen Sätzen. Freie
  Alltagssprache, Lärm, Telefonqualität oder Fachsprache wurden nicht systematisch getestet.
- Bei freier Rede werden manchmal Satzteile zusammengezogen; Namen, Zahlen und seltene Wörter können falsch sein.
  Wie jedes Whisper-Modell kann es bei Stille oder Lärm Text erfinden.
- Nicht für Anwendungen gedacht, bei denen Fehler ernste Folgen haben (z.B. Medizin, Recht), ohne menschliche Kontrolle.

## Daten und Lizenzen

Das Modell steht unter der **{{lizenz_name}}-Lizenz**. Benutzt wurden ausschliesslich Daten, deren Lizenz
eine Veröffentlichung erlaubt:

- **Whisper large-v3**, OpenAI, MIT-Lizenz. Radford et al. (2022): *Robust Speech Recognition via Large-Scale Weak Supervision.*
- **SPC_R – Swiss Parliaments Corpus Re-Imagined**, FHNW Institut für Data Science (i4ds),
  [i4ds/spc_r](https://huggingface.co/datasets/i4ds/spc_r), **CC BY 4.0**.
- **All Swiss German Dialects Test Set**, FHNW i4ds, **MIT-Lizenz**
  ([cs.technik.fhnw.ch/i4ds-datasets](https://cs.technik.fhnw.ch/i4ds-datasets)).
- **Eigene Aufnahmen** mit Alltagswortschatz, 17 min, nur fürs Training verwendet und nicht veröffentlicht.

Herzlichen Dank an die FHNW für die offenen Datensätze.

---

# English

This model listens to **Swiss German** and writes **Standard German text**. It is a LoRA fine-tune of
[openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3), trained on openly licensed data
(Bernese parliament debates and recordings from all Swiss German dialect regions) plus 17 minutes of our own recordings.

- **Version:** {{version}}
- **Live demo:** [{{hf_user}}/{{space_repo}}](https://huggingface.co/spaces/{{hf_user}}/{{space_repo}})
- **Fast version (faster-whisper / CTranslate2, int8):** [{{hf_user}}/{{ct2_repo}}](https://huggingface.co/{{hf_user}}/{{ct2_repo}})
- **Code:** {{github_url}}

## Results

WER = word error rate (lower is better), BLEU (higher is better), against unmodified Whisper large-v3 on the same audio.

{{tab_gesamt_en}}

{{kanton_titel_en}}

## Training

LoRA (r={{lora_r}}, alpha={{lora_alpha}}) on all attention and MLP layers, merged into the base weights afterwards.
Data: SPC_R ({{spc_stunden}} h, Bern cantonal parliament) plus the training part of the FHNW dialect test set
({{dialekt_aufnahmen}} recordings, {{dialekt_personen}} speakers, {{dialekt_stunden}} h){{zusatzdaten_en}}. The dialect set was split **by speaker**,
so no test speaker was seen in training (split file in the code repository). Learning rate {{lernrate}}, batch {{batch}},
best checkpoint at step {{bester_schritt}}, {{gpu}}.

## Limitations

- Output is Standard German, not dialect spelling. The model rephrases like the reference texts
  (e.g. Swiss German perfect tense → German simple past); part of the dialect-test gain comes from learning this style.
- Training data is mostly Bernese; Valais, Fribourg, Thurgau and Solothurn dialects remain hardest.
- Test sets are small (SPC_R: 100 clips, same source as training) or read speech (dialect set). Spontaneous speech,
  noise, phone audio and domain-specific vocabulary were not systematically evaluated.
- Like any Whisper model it can hallucinate on silence or noise. Not intended for high-stakes use without human review.

## Data and licenses

Model license: **{{lizenz_name}}**. Training data: our own recordings (17 min, not published), SPC_R ([i4ds/spc_r](https://huggingface.co/datasets/i4ds/spc_r), CC BY 4.0)
and the FHNW *All Swiss German Dialects Test Set* (MIT), both by FHNW i4ds. Base model: Whisper large-v3 (OpenAI, MIT).
