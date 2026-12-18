"""Gschribe als Hugging Face Space (Gradio-SDK, ZeroGPU).

Dieselbe Web-App wie lokal (server.py, static/), nur rechnet das Modell hier auf einer geteilten
GPU von Hugging Face (ZeroGPU). Die GPU wird nur für die Dauer des Abschreibens belegt.

Ist das GPU-Kontingent eines Besuchers aufgebraucht, rechnet die schnelle int8-Version des Modells
(faster-whisper) auf der CPU des Space weiter. Langsamer, aber die Seite funktioniert immer.

Lokal (ohne ZeroGPU) läuft die Datei ebenfalls, dann auf CUDA, MPS oder CPU:
    MODEL_ID=models/large-v3-lauf6/best python app.py
"""
import os
import sys
import threading

import spaces  # muss vor torch geladen werden (ZeroGPU)
import gradio as gr
import torch

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HIER)

import engine  # noqa: E402

MODEL_ID = os.environ.get("MODEL_ID", "WenjaDebug/whisper-large-v3-schweizerdeutsch")
CPU_MODEL_ID = os.environ.get("CPU_MODEL_ID", MODEL_ID + "-ct2")
SR = engine.SR
_pipe = None
_cpu = None
_cpu_lock = threading.Lock()


def _device():
    if os.environ.get("SPACES_ZERO_GPU") or torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _gpu_dauer(audio, beam_size):
    """So viele Sekunden GPU werden reserviert: wenig, damit auch ein fast leeres Kontingent reicht."""
    return min(60, 10 + int(len(audio) / SR * 0.3))


def _cpu_kerne():
    """Wirklich verfügbare Kerne (Container-Grenze), nicht die des ganzen Servers."""
    try:
        quota, periode = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            return max(1, int(int(quota) / int(periode)))
    except Exception:
        pass
    try:
        return max(1, min(len(os.sched_getaffinity(0)), 8))
    except Exception:
        return 4


def _cpu_modell():
    global _cpu
    with _cpu_lock:
        if _cpu is None:
            from faster_whisper import WhisperModel
            kerne = _cpu_kerne()
            print(f"Lade {CPU_MODEL_ID} für die CPU ({kerne} Kerne) ...", flush=True)
            _cpu = WhisperModel(CPU_MODEL_ID, device="cpu", compute_type="int8", cpu_threads=kerne)
            print("CPU-Modell bereit", flush=True)
    return _cpu


def _auf_cpu(audio, beam_size):
    segs, _ = _cpu_modell().transcribe(audio, language="de", task="transcribe", beam_size=beam_size,
                                       vad_filter=len(audio) > 30 * SR, condition_on_previous_text=False)
    for s in segs:
        if s.no_speech_prob > 0.6 and s.avg_logprob < -1.0:
            continue
        yield round(s.start, 2), round(s.end, 2), s.text.strip()


def _sprache(audio):
    """Abschnitte mit Sprache in Sekunden (Silero-VAD aus faster-whisper, läuft auf der CPU in Millisekunden).
    Whisper erfindet bei Aufnahmen ohne Sprache gern Sätze wie «Vielen Dank.»; die werden so aussortiert."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    ts = get_speech_timestamps(audio.astype("float32"), VadOptions(min_silence_duration_ms=500, speech_pad_ms=200))
    return [(t["start"] / SR, t["end"] / SR) for t in ts]


def _hat_sprache(start, end, bereiche, dauer):
    """True, wenn der Abschnitt start..end mindestens 0,25 s mit erkannter Sprache überlappt.
    Whisper gibt beim letzten Abschnitt manchmal ein Ende nach dem Aufnahmeende an, deshalb kappen."""
    end = dauer if end is None else min(end, dauer)
    if end <= start:
        return True  # ohne brauchbare Zeitangabe lieber behalten
    return sum(max(0.0, min(end, b) - max(start, a)) for a, b in bereiche) >= 0.25


def _ist_kontingent(e):
    t = f"{type(e).__name__} {e}".lower()
    return "zerogpu" in t or "quota" in t or "gpu limit" in t or "gpu task" in t or "no gpu" in t


@spaces.GPU(duration=_gpu_dauer)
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
        try:
            bereiche = _sprache(audio)
        except Exception as e:  # VAD ist nur ein Filter: im Fehlerfall alles abschreiben
            print(f"VAD nicht verfügbar ({type(e).__name__}), ohne Sprachfilter", flush=True)
            bereiche = None
        if bereiche is not None and sum(b - a for a, b in bereiche) < 0.25:
            return  # keine Sprache in der Aufnahme: nichts abschreiben, nichts erfinden
        with self.lock:
            try:
                teile = _abschreiben(audio, beam_size)
            except Exception as e:
                if not _ist_kontingent(e):
                    raise
                print(f"GPU nicht verfügbar ({type(e).__name__}), rechne auf der CPU", flush=True)
                teile = _auf_cpu(audio, beam_size)  # gleiche Suche wie auf der GPU
            for start, end, text in teile:
                if text and (bereiche is None or _hat_sprache(start, end, bereiche, len(audio) / SR)):
                    yield {"start": start, "end": end, "text": text}


engine.Engine = GPUEngine
if os.environ.get("SPACES_ZERO_GPU"):
    threading.Thread(target=_cpu_modell, daemon=True).start()  # Rückfallebene schon beim Start laden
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
