"""Gschribe als Hugging Face Space (Gradio-SDK, ZeroGPU).

Dieselbe Web-App wie lokal (server.py, static/), nur rechnet das Modell hier auf einer geteilten
GPU von Hugging Face (ZeroGPU). Die GPU wird nur für die Dauer des Abschreibens belegt.

Lokal (ohne ZeroGPU) läuft die Datei ebenfalls, dann auf CUDA, MPS oder CPU:
    MODEL_ID=models/large-v3-lauf6/best python app.py
"""
import os
import sys

import spaces  # muss vor torch geladen werden (ZeroGPU)
import gradio as gr
import torch

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HIER)

import engine  # noqa: E402

MODEL_ID = os.environ.get("MODEL_ID", "WenjaDebug/whisper-large-v3-schweizerdeutsch")
SR = engine.SR
_pipe = None


def _device():
    if os.environ.get("SPACES_ZERO_GPU") or torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@spaces.GPU(duration=40)
def _abschreiben(audio, beam_size):
    """Läuft auf der GPU. Gibt die Abschnitte als (start, end, text) zurück."""
    out = _pipe({"raw": audio, "sampling_rate": SR}, return_timestamps=True,
                generate_kwargs={"language": "german", "task": "transcribe", "num_beams": beam_size})
    dauer = round(len(audio) / SR, 2)
    teile = []
    for c in out.get("chunks") or [{"timestamp": (0.0, dauer), "text": out["text"]}]:
        start, end = c.get("timestamp") or (0.0, dauer)
        teile.append((round(start or 0.0, 2), round(end if end is not None else dauer, 2), c["text"].strip()))
    return teile


class GPUEngine(engine.Engine):
    def _load_hf(self, model, device):
        global _pipe
        from transformers import pipeline
        dev = _device()
        print(f"Lade {model} mit transformers ({dev}) ...", flush=True)
        _pipe = pipeline("automatic-speech-recognition", model=model, device=dev,
                         dtype=torch.float32 if dev == "cpu" else torch.float16, chunk_length_s=30)
        self.kind, self.device = "transformers", "ZeroGPU" if os.environ.get("SPACES_ZERO_GPU") else dev

    def _roh(self, audio, beam_size):
        with self.lock:
            for start, end, text in _abschreiben(audio, beam_size):
                if text:
                    yield {"start": start, "end": end, "text": text}


engine.Engine = GPUEngine
os.environ.setdefault("MODEL_ID", MODEL_ID)
sys.argv = [sys.argv[0], "--live", "aus", "--markieren", "aus", "--sammeln", "aus",
            "--max-sec", os.environ.get("MAX_SEC", "120"), "--beam", os.environ.get("BEAM", "5"),
            "--host", "0.0.0.0", "--port", os.environ.get("PORT", "7860")]

import server  # noqa: E402  (baut die FastAPI-App mit dem Modell oben)

# Gradio startet den Webserver (so verlangt es Hugging Face für ZeroGPU). Danach kommen die Seiten
# und Schnittstellen aus server.py vor die Gradio-Routen: Unter / erscheint die Gschribe-Seite.
# Die schlichte Gradio-Oberfläche bleibt als Schnittstelle für Programme erreichbar (api_name "transkribieren").
def _gradio_transkribieren(pfad):
    if not pfad:
        return ""
    wav = engine.read_audio(open(pfad, "rb").read(), server.args.max_sec)[: server.args.max_sec * SR]
    return server.engine.text(wav)


with gr.Blocks(title="Gschribe") as _oberflaeche:
    audio_in = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Audio")
    text_out = gr.Textbox(label="Hochdeutscher Text", lines=4)
    gr.Button("Abschreiben", variant="primary").click(_gradio_transkribieren, audio_in, text_out,
                                                       api_name="transkribieren")

if __name__ == "__main__":
    _oberflaeche.queue(max_size=20).launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)),
                                           prevent_thread_lock=True, show_error=True, ssr_mode=False)
    gapp = _oberflaeche.server_app if getattr(_oberflaeche, "server_app", None) else _oberflaeche.app
    eigene = [r for r in server.app.router.routes if getattr(r, "path", "") not in ("/openapi.json",)]
    gapp.router.routes[0:0] = eigene
    print(f"Gschribe-Seite eingehängt ({len(eigene)} Routen)", flush=True)
    _oberflaeche.block_thread()
