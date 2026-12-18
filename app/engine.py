"""Das "Gehirn" der App: Modell laden, Audio lesen, Text erzeugen.

Wird von server.py (Web-App) und diktat.py (Diktier-Programm) gemeinsam benutzt.
So gibt es den Modell-Code nur einmal.

Welche Modelle gehen?
  - Ordner mit model.bin (CTranslate2, von convert_ct2.py)  -> faster-whisper (schnell, empfohlen)
  - Hugging-Face-Name eines ct2-Modells, z.B. WenjaDebug/whisper-large-v3-schweizerdeutsch-ct2
  - normaler Transformers-Ordner (model.safetensors)          -> transformers (langsamer, braucht torch)
  - "demo"                                                     -> kein Modell, nur Beispieltext (zum Testen des Designs)
"""
import io
import os
import platform
import re
import threading
import time

import numpy as np

SR = 16000  # Whisper braucht 16 kHz mono
WORTLISTE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wortliste.tsv")


# ---------------------------------------------------------------- Wortliste (feste Korrekturen)
def lade_wortliste(pfad: str = WORTLISTE):
    """Liest wortliste.tsv: pro Zeile  falsch<TAB>richtig  (# = Kommentar).

    Gross-/Kleinschreibung beim Suchen egal; nur ganze Wörter. Längere Einträge zuerst,
    damit «Hoi zäme» vor «Hoi» greift. Fehlt die Datei: keine Korrekturen."""
    regeln = []
    if not pfad or not os.path.isfile(pfad):
        return regeln
    for zeile in open(pfad, encoding="utf-8"):
        zeile = zeile.rstrip("\n")
        if not zeile.strip() or zeile.lstrip().startswith("#") or "\t" not in zeile:
            continue
        falsch, richtig = (t.strip() for t in zeile.split("\t", 1))
        if falsch:
            regeln.append((falsch, richtig))
    regeln.sort(key=lambda r: -len(r[0]))
    # Gross/klein muss passen (ausser am Satzanfang): «gotte» (= galt) bleibt, «Gotte» wird ersetzt;
    # «hässig» wird ersetzt, der Familienname «Hässig» mitten im Satz nicht
    return [(re.compile(r"(?<!\w)" + re.escape(f).replace(r"\ ", r"\s+") + r"(?!\w)", re.IGNORECASE), r,
             f[:1].isupper()) for f, r in regeln]


def korrigiere(text: str, regeln) -> str:
    """Wendet die Wortliste an. Am Satzanfang wird der Ersatz gross geschrieben."""
    for muster, richtig, gross in regeln:
        def ersatz(m, richtig=richtig, gross=gross):
            davor = m.string[:m.start()].rstrip()
            satzanfang = not davor or davor[-1] in ".!?:"
            if gross and m.group(0)[:1].islower():
                return m.group(0)
            if not gross and m.group(0)[:1].isupper() and not satzanfang:
                return m.group(0)
            if satzanfang and richtig:
                return richtig[:1].upper() + richtig[1:]
            return richtig
        text = muster.sub(ersatz, text)
    return re.sub(r"\s{2,}", " ", text).strip()


UNSICHER = float(os.environ.get("UNSICHER", 0.5))  # Wörter unter dieser Wahrscheinlichkeit werden markiert


def _norm(w: str) -> str:
    return re.sub(r"[^\w]", "", w.lower().replace("ß", "ss"))


def schweizer_schreibung(text: str) -> str:
    """In der Schweiz schreibt man kein Eszett: gross statt groß, heiss statt heiß."""
    return text.replace("ß", "ss")


# ---------------------------------------------------------------- Audio lesen
def read_audio(data: bytes, max_sec: float = 0) -> np.ndarray:
    """Beliebige Audiodatei (Bytes) -> float32-Array mit 16 kHz mono.

    1. Versuch: soundfile (wav, flac, ogg, mp3). Die Web-App schickt immer WAV, das geht hier.
    2. Versuch: PyAV (m4a, webm, mp4 ...). Eigener Decoder, weil faster_whisper.decode_audio mit av 19 kaputt ist.
    max_sec > 0: nur so viel lesen (spart Speicher bei sehr langen Dateien). Eine Sekunde mehr als erlaubt wird
    gelesen, damit der Server merkt, dass gekürzt wurde.
    """
    try:
        import soundfile as sf
        with sf.SoundFile(io.BytesIO(data)) as f:
            sr = f.samplerate
            frames = int((max_sec + 1) * sr) if max_sec else -1
            audio = f.read(frames=frames, dtype="float32", always_2d=True).mean(axis=1)
    except Exception:
        audio, sr = _read_av(data, int((max_sec + 1) * SR) if max_sec else 0), SR
    if sr != SR:
        audio = _resample(audio, sr, SR)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _read_av(data: bytes, limit: int = 0) -> np.ndarray:
    import av
    out, n = [], 0
    with av.open(io.BytesIO(data)) as c:
        res = av.AudioResampler(format="s16", layout="mono", rate=SR)
        for frame in c.decode(audio=0):
            for f in res.resample(frame):
                out.append(f.to_ndarray().reshape(-1))
                n += out[-1].size
            if limit and n >= limit:
                break
        for f in res.resample(None):
            out.append(f.to_ndarray().reshape(-1))
    if not out:
        raise ValueError("Keine Tonspur gefunden")
    return np.concatenate(out).astype(np.float32) / 32768.0


def _resample(audio, sr_in, sr_out):
    try:
        import soxr
        return soxr.resample(audio, sr_in, sr_out)
    except ImportError:
        pass
    try:
        import librosa
        return librosa.resample(audio, orig_sr=sr_in, target_sr=sr_out)
    except ImportError:  # einfache lineare Interpolation als letzte Lösung
        n = int(len(audio) * sr_out / sr_in)
        return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)


# ---------------------------------------------------------------- Modell
class Engine:
    """Lädt ein Modell einmal und schreibt danach beliebig viele Aufnahmen ab.

    transcribe() liefert die Sätze einzeln (Generator), damit die App den Text
    schon anzeigen kann, während der Rest noch gerechnet wird.
    """

    def __init__(self, model: str, device: str = "auto", compute: str = "auto", threads: int = 0,
                 beam_size: int = 5, wortliste: bool = True):
        self.model_name = model
        self.beam_size = beam_size
        self.lock = threading.Lock()  # ein Modell rechnet immer nur eine Aufnahme gleichzeitig
        self.kind = "demo"
        self.device = "-"
        self.wortliste = lade_wortliste() if wortliste else []
        if self.wortliste:
            print(f"Wortliste: {len(self.wortliste)} Korrekturen aus {WORTLISTE}", flush=True)
        t0 = time.time()
        if model == "demo":
            pass
        elif os.path.isfile(os.path.join(model, "model.bin")) or (not os.path.exists(model) and model.endswith("ct2")):
            self._load_fw(model, device, compute, threads)
        else:
            self._load_hf(model, device)
        self.load_seconds = time.time() - t0
        print(f"Modell bereit: {model} ({self.kind}, {self.device}, Beam {beam_size}) in {self.load_seconds:.0f} s",
              flush=True)
        self.markieren = False   # unsichere Wörter mitliefern (Wort-Wahrscheinlichkeit < UNSICHER)

    # faster-whisper / CTranslate2 --------------------------------------------
    def _load_fw(self, model, device, compute, threads):
        from faster_whisper import WhisperModel
        threads = threads or min(os.cpu_count() or 4, 8)
        if device == "auto":
            try:
                import ctranslate2
                has_cuda = ctranslate2.get_cuda_device_count() > 0
            except Exception:
                has_cuda = False
            if has_cuda:
                tries = [("cuda", "float16")]
            elif platform.system() == "Darwin" and platform.machine() == "arm64":
                tries = [("mps", "float16"), ("cpu", "int8")]  # Apple Silicon: MPS war doppelt so schnell
            else:
                tries = [("cpu", "int8")]
        else:
            tries = [(device, compute if compute != "auto" else ("int8" if device == "cpu" else "float16"))]
        err = None
        for dev, comp in tries:
            try:
                print(f"Lade {model} mit faster-whisper ({dev}, {comp}) ...", flush=True)
                self.fw = WhisperModel(model, device=dev, compute_type=comp, cpu_threads=threads)
                self.kind, self.device = "faster-whisper", f"{dev}/{comp}"
                return
            except Exception as e:  # z.B. MPS in dieser ctranslate2-Version nicht vorhanden
                print(f"  ging nicht ({e}), versuche nächste Variante", flush=True)
                err = e
        raise err

    # transformers -------------------------------------------------------------
    def _load_hf(self, model, device):
        import torch
        from transformers import pipeline
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float32 if device == "cpu" else torch.float16
        print(f"Lade {model} mit transformers ({device}) ...", flush=True)
        self.pipe = pipeline("automatic-speech-recognition", model=model, device=device, dtype=dtype,
                             chunk_length_s=30)
        self.kind, self.device = "transformers", device

    # Abschreiben ---------------------------------------------------------------
    def transcribe(self, audio: np.ndarray, beam_size: int = 0):
        """Gibt nacheinander dict(start, end, text) zurück, schon mit der Wortliste korrigiert.
        beam_size: 0 = Standard des Servers, 1 = schnell (Live-Vorschau), 5 = genau."""
        beam = beam_size or self.beam_size
        fertig = lambda t: schweizer_schreibung(korrigiere(t, self.wortliste))
        for seg in self._roh(audio, beam):
            woerter = seg.pop("woerter", None)
            seg["text"] = fertig(seg["text"])
            if not seg["text"]:
                continue
            if woerter:
                unsicher = {_norm(w) for w, p in woerter if p < UNSICHER and _norm(w)}
                seg["unsicher"] = [w for w in seg["text"].split() if _norm(w) in unsicher]
            yield seg

    def _roh(self, audio: np.ndarray, beam_size: int):
        with self.lock:
            if self.kind == "faster-whisper":
                opts = dict(language="de", task="transcribe", beam_size=beam_size,
                            vad_filter=len(audio) > 30 * SR,  # lange Aufnahmen: Pausen überspringen
                            condition_on_previous_text=False)
                segs = None
                if self.markieren and beam_size > 1:
                    try:  # Wort-Wahrscheinlichkeiten: alles zuerst ausrechnen, damit ein Fehler nichts doppelt liefert
                        segs = list(self.fw.transcribe(audio, word_timestamps=True, **opts)[0])
                    except Exception as e:
                        print(f"Markieren geht mit diesem Modell nicht ({type(e).__name__}), schalte es ab", flush=True)
                        self.markieren = False
                if segs is None:
                    segs, _ = self.fw.transcribe(audio, **opts)
                for s in segs:
                    t = s.text.strip()
                    # Stille: Whisper erfindet dann gern Sätze («Untertitel im Auftrag des ZDF»). Solche weglassen.
                    if s.no_speech_prob > 0.6 and s.avg_logprob < -1.0:
                        continue
                    if t:
                        seg = {"start": round(s.start, 2), "end": round(s.end, 2), "text": t}
                        if getattr(s, "words", None):
                            seg["woerter"] = [(w.word, w.probability) for w in s.words]
                        yield seg
            elif self.kind == "transformers":
                out = self.pipe({"raw": audio, "sampling_rate": SR},
                                generate_kwargs={"language": "german", "task": "transcribe",
                                                 "num_beams": beam_size})
                yield {"start": 0.0, "end": round(len(audio) / SR, 2), "text": out["text"].strip()}
            else:
                yield from _demo(audio)

    def text(self, audio: np.ndarray, beam_size: int = 0) -> str:
        return " ".join(s["text"] for s in self.transcribe(audio, beam_size)).strip()


def _demo(audio):
    """Platzhalter ohne Modell: zeigt, wie die App aussieht und sich anfühlt."""
    saetze = ["Das ist eine Demo ohne Modell.",
              "Mit dem richtigen Modell steht hier der hochdeutsche Text deiner Aufnahme.",
              "Starte die App dafür mit --model und dem Pfad zu deinem Modell."]
    dur = len(audio) / SR
    for i, s in enumerate(saetze):
        time.sleep(0.5)
        yield {"start": round(i * dur / 3, 2), "end": round((i + 1) * dur / 3, 2), "text": s}
