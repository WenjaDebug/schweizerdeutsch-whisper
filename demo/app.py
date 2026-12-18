"""Demo-App: Schweizerdeutsch sprechen -> Hochdeutscher Text.

Start (im Projektordner, mit aktivierter .venv):
    python app.py
Dann im Browser http://127.0.0.1:7860 öffnen.

Anderes Modell (z.B. ein neues, besseres):
    python app.py --model models/ANDERES-MODELL
Zum Vergleich ein zweites Modell daneben anzeigen:
    python app.py --compare openai/whisper-large-v3

Schnelles Modell (von convert_ct2.py, Ordner mit model.bin) wird automatisch
mit faster-whisper geladen:
    python app.py --model models/large-v3-spc-dialekt-ct2-int8

Die App bleibt immer gleich; nur der Modellpfad ändert sich.
"""
import argparse
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import gradio as gr
import librosa
import torch
from transformers import pipeline
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

p = argparse.ArgumentParser()
p.add_argument("--model", default="models/large-v3-spc-2000",
               help="Ordner mit dem trainierten Modell oder ein Hugging-Face-Name")
p.add_argument("--compare", default=None,
               help="optional: zweites Modell zum Vergleich, z.B. openai/whisper-large-v3")
p.add_argument("--fw-device", default="cpu", help="faster-whisper: cpu oder mps")
p.add_argument("--fw-compute", default="int8", help="faster-whisper: int8, float16 ...")
p.add_argument("--threads", type=int, default=4,
               help="CPU-Kerne für ein schnelles (faster-whisper) Modell")
p.add_argument("--share", action="store_true",
               help="erzeugt einen öffentlichen Link für 72 h (nur wenn du es willst)")
args = p.parse_args()

if torch.cuda.is_available():
    device, dtype = "cuda", torch.float16
elif torch.backends.mps.is_available():
    device, dtype = "mps", torch.float16
else:
    device, dtype = "cpu", torch.float32


def load(name):
    if os.path.isfile(os.path.join(name, "model.bin")):  # CTranslate2-Ordner -> faster-whisper
        from faster_whisper import WhisperModel
        print(f"Lade {name} mit faster-whisper ({args.fw_device}, {args.fw_compute}) ...")
        t0 = time.time()
        fw = WhisperModel(name, device=args.fw_device, compute_type=args.fw_compute, cpu_threads=args.threads)
        print(f"  geladen in {time.time() - t0:.0f} s")

        def asr(inp, generate_kwargs=None):
            segs, _ = fw.transcribe(inp["raw"], language="de", task="transcribe", beam_size=1,
                                    vad_filter=False, condition_on_previous_text=False)
            return {"text": " ".join(s.text.strip() for s in segs)}
        return asr
    print(f"Lade {name} auf {device} ...")
    t0 = time.time()
    asr = pipeline("automatic-speech-recognition", model=name, device=device,
                   dtype=dtype, chunk_length_s=30)
    print(f"  geladen in {time.time() - t0:.0f} s")
    return asr


models = {args.model: load(args.model)}
if args.compare:
    models[args.compare] = load(args.compare)


def transcribe(audio_path):
    if audio_path is None:
        return ["Bitte zuerst etwas aufnehmen oder eine Datei hochladen."] * len(models)
    audio, _ = librosa.load(audio_path, sr=16000)  # Whisper braucht 16 kHz mono
    texts = []
    for name, asr in models.items():
        t0 = time.time()
        out = asr({"raw": audio, "sampling_rate": 16000},
                  generate_kwargs={"language": "german", "task": "transcribe"})
        texts.append(f"{out['text'].strip()}\n\n({time.time() - t0:.1f} s)")
    return texts


with gr.Blocks(title="Schweizerdeutsch -> Hochdeutsch") as demo:
    gr.Markdown("# Schweizerdeutsch → Hochdeutsch\n"
                "Nimm etwas auf Schweizerdeutsch auf (oder lade eine Audiodatei hoch) "
                "und klick auf **Transkribieren**.")
    audio_in = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Audio")
    button = gr.Button("Transkribieren", variant="primary")
    outputs = [gr.Textbox(label=f"Modell: {name}", lines=4) for name in models]
    button.click(transcribe, inputs=audio_in, outputs=outputs)

demo.launch(share=args.share)
