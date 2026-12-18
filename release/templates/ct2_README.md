---
language:
  - gsw
  - de
license: {{lizenz}}
base_model: {{hf_user}}/{{model_repo}}
base_model_relation: quantized
pipeline_tag: automatic-speech-recognition
library_name: ctranslate2
tags:
  - whisper
  - faster-whisper
  - swiss-german
  - schweizerdeutsch
---

# Whisper large-v3 Schweizerdeutsch → Hochdeutsch (faster-whisper, int8)

Schnelle Version von **[{{hf_user}}/{{model_repo}}](https://huggingface.co/{{hf_user}}/{{model_repo}})**
({{version}}), umgewandelt ins CTranslate2-Format für [faster-whisper](https://github.com/SYSTRAN/faster-whisper),
Gewichte in int8 (1.5 GB statt 2.9 GB). Läuft auf Windows, Linux und Mac (CPU, NVIDIA-GPU, experimentell Apple MPS).

*Fast CTranslate2/int8 version of [{{hf_user}}/{{model_repo}}](https://huggingface.co/{{hf_user}}/{{model_repo}})
for faster-whisper. Swiss German speech in, Standard German text out. Results, training details, limitations and
data sources: see the main model card.*

```python
from faster_whisper import WhisperModel

model = WhisperModel("{{hf_user}}/{{ct2_repo}}", device="cpu", compute_type="int8")  # oder device="cuda"
segments, _ = model.transcribe("aufnahme.wav", language="de", beam_size=1, condition_on_previous_text=False)
print(" ".join(s.text.strip() for s in segments))
```

## Geschwindigkeit und Genauigkeit / Speed and accuracy

Gemessen mit Lauf 3 auf einem MacBook (M4, 16 GB), 50 Aufnahmen aus dem Dialekt-Testset (405 s Audio).
Faktor = Rechenzeit ÷ Audiodauer (tiefer ist schneller).

| Variante | Faktor | WER | BLEU |
|---|---|---|---|
| transformers, MPS, float16 | 0.55 | 0.234 | 63.2 |
| faster-whisper, MPS, float16 (diese Gewichte) | **0.28** | 0.236 | 63.3 |
| faster-whisper, CPU, int8 | 0.82 | 0.240 | 61.9 |

Ergebnisse, Grenzen und Datenquellen: siehe Hauptmodell. Demo: [{{hf_user}}/{{space_repo}}](https://huggingface.co/spaces/{{hf_user}}/{{space_repo}}).

Lizenz: {{lizenz_name}}. Daten: SPC_R (FHNW i4ds, CC BY 4.0), All Swiss German Dialects Test Set (FHNW i4ds, MIT). Basismodell: Whisper large-v3 (OpenAI, MIT).
