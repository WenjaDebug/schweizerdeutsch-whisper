---
title: Gschribe
emoji: 🎙️
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
license: {{lizenz}}
models:
  - {{hf_user}}/{{model_repo}}
short_description: Swiss German speech to Standard German text
---

# Gschribe: Schweizerdeutsch reden, Hochdeutsch lesen

Web-App für das Modell [{{hf_user}}/{{model_repo}}](https://huggingface.co/{{hf_user}}/{{model_repo}})
({{version}}). Aufnahme direkt im Browser, auf dem Handy und am Computer, Datei-Upload, Kopieren und Teilen.
Das Modell rechnet auf einer geteilten GPU von Hugging Face (ZeroGPU), höchstens 2 Minuten pro Aufnahme.
Aufnahmen werden nur abgeschrieben und nicht gespeichert.

Web app for a Whisper large-v3 fine-tune that turns Swiss German speech into Standard German text.
Code: {{github_url}}

Die Beispiel-Aufnahmen stammen aus dem «All Swiss German Dialects Test Set» der FHNW (MIT-Lizenz).
Schrift: Instrument Sans (SIL Open Font License).
