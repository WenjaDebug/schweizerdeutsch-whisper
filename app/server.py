"""Web-App: Schweizerdeutsch sprechen -> hochdeutscher Text. Läuft im Browser auf Computer und Handy.

Start (im Projektordner, .venv aktiv):
    python app/server.py --model models/large-v3-lauf5-ct2-int8
Dann im Browser: http://localhost:7860

Weitere Möglichkeiten:
    python app/server.py --model demo                 # ohne Modell, nur zum Anschauen des Designs
    python app/server.py --model ... --handy          # auch vom Handy im gleichen WLAN erreichbar (HTTPS)
    python app/server.py --model WenjaDebug/whisper-large-v3-schweizerdeutsch-ct2   # direkt von Hugging Face

Aufbau:
    engine.py         -> Modell laden und Text erzeugen (gleich wie im Diktier-Programm)
    server.py         -> dieser Webserver (FastAPI): liefert die Seite aus und nimmt Audio entgegen
    static/           -> die Seite selbst (HTML, CSS, JavaScript), läuft im Browser
    app_config.json   -> Name, Texte, Ergebnisse, die auf der Seite stehen

Schnittstelle (für andere Programme):
    POST /api/transcribe  (Formularfeld "audio" = Datei)  -> Zeilen mit JSON, Satz für Satz
    GET  /api/info                                         -> Name, Modell, Ergebnisse
"""
import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))

import uvicorn  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from starlette.concurrency import iterate_in_threadpool  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from engine import SR, Engine, read_audio  # noqa: E402

p = argparse.ArgumentParser(description="Web-App für das Schweizerdeutsch-Modell")
p.add_argument("--model", default=os.environ.get("MODEL_ID", "models/large-v3-lauf5-ct2-int8"),
               help="Modellordner, Hugging-Face-Name oder 'demo'")
p.add_argument("--device", default=os.environ.get("DEVICE", "auto"), help="auto, cpu, mps oder cuda")
p.add_argument("--compute", default=os.environ.get("COMPUTE", "auto"), help="auto, int8, float16 ...")
p.add_argument("--beam", type=int, default=int(os.environ.get("BEAM", 5)),
               help="Beam Search: 5 = mehrere ganze Sätze prüfen (genauer, Standard), 1 = am schnellsten")
p.add_argument("--live", choices=["auto", "an", "aus"], default=os.environ.get("LIVE", "auto"),
               help="Text schon während der Aufnahme zeigen. auto = nur mit Grafikchip (Mac, NVIDIA), auf reiner CPU zu langsam")
p.add_argument("--markieren", choices=["an", "aus"], default=os.environ.get("MARKIEREN", "an"),
               help="unsichere Wörter im Text unterstreichen (Whisper ist sich dort unter 50 %% sicher)")
p.add_argument("--sammeln", choices=["an", "aus"], default=os.environ.get("SAMMELN", "an"),
               help="Korrekturen im Text samt Audio nach data/korrekturen speichern (Trainingsmaterial)")
p.add_argument("--keine-wortliste", action="store_true", help="wortliste.tsv nicht anwenden (zum Vergleichen)")
p.add_argument("--threads", type=int, default=int(os.environ.get("THREADS", 0)), help="CPU-Kerne (0 = automatisch)")
p.add_argument("--max-sec", type=int, default=int(os.environ.get("MAX_SEC", 600)),
               help="längste erlaubte Aufnahme in Sekunden")
p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
p.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
p.add_argument("--handy", action="store_true",
               help="im WLAN erreichbar machen, mit HTTPS (sonst erlaubt das Handy das Mikrofon nicht)")
p.add_argument("--config", default=str(HIER / "app_config.json"))
args = p.parse_args()

CFG = json.load(open(args.config, encoding="utf-8"))
engine = Engine(args.model, device=args.device, compute=args.compute, threads=args.threads,
                beam_size=args.beam, wortliste=not args.keine_wortliste)

LIVE = args.live == "an" or (args.live == "auto" and engine.kind != "demo" and not engine.device.startswith("cpu"))
print(f"Live-Text während der Aufnahme: {'an' if LIVE else 'aus'}", flush=True)
engine.markieren = args.markieren == "an" and engine.kind == "faster-whisper"
SAMMELN = args.sammeln == "an" and engine.kind != "demo"
KORREKTUREN = Path(os.environ.get("KORREKTUREN", "data/korrekturen"))

app = FastAPI(title=CFG["name"], docs_url="/api/docs", redoc_url=None)
REIHE = asyncio.Lock()       # das Modell rechnet eine Aufnahme nach der anderen
MAX_WARTEND = int(os.environ.get("MAX_QUEUE", 4))
wartend = 0
app.mount("/static", StaticFiles(directory=HIER / "static"), name="static")
BEISPIELE = HIER / "examples"


@app.get("/")
def index():
    return FileResponse(HIER / "static" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/manifest.webmanifest")
def manifest():
    """Damit man die App auf dem Handy-Startbildschirm ablegen kann (wie eine echte App)."""
    m = json.load(open(HIER / "static" / "manifest.webmanifest", encoding="utf-8"))
    m["name"] = f"{CFG['name']}: Schweizerdeutsch zu Hochdeutsch"
    m["short_name"] = CFG["name"]
    return JSONResponse(m, media_type="application/manifest+json")


@app.get("/examples/{name}")
def beispiel(name: str):
    f = (BEISPIELE / name).resolve()
    if f.parent != BEISPIELE.resolve() or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f)


@app.get("/api/info")
def info():
    d = {k: v for k, v in CFG.items() if not k.startswith("_")}
    d["beispiele"] = [b for b in CFG.get("beispiele", []) if (BEISPIELE / b["datei"]).is_file()]
    d["modell_name"] = os.path.basename(engine.model_name.rstrip("/"))
    d["modell_typ"] = engine.kind
    d["geraet"] = engine.device
    d["max_sec"] = args.max_sec
    d["demo"] = engine.kind == "demo"
    d["live"] = LIVE
    d["markieren"] = engine.markieren
    d["sammeln"] = SAMMELN
    return d


@app.post("/api/live")
async def live(audio: UploadFile = File(...), genau: bool = Form(False)):
    """Live-Text während der Aufnahme. Die Seite schickt kurze Stücke (16-kHz-WAV, max. 30 s):
    genau=0: Vorschau, schnell (Beam 1). Rechnet das Modell gerade, wird sie übersprungen statt zu warten.
    genau=1: ein fertiger Satz (nach einer Pause), sorgfältig mit Beam Search und Wortliste."""
    if not LIVE:
        raise HTTPException(404, "Live-Text ist auf diesem Server aus")
    data = await audio.read()
    if not data or len(data) > 5 * 1024 * 1024:
        raise HTTPException(400, "Stück fehlt oder ist zu gross")
    if not genau and REIHE.locked():
        return {"text": None, "besetzt": True}
    wav = await run_in_threadpool(read_audio, data, 30)
    if len(wav) < 0.4 * SR:
        return {"text": ""}
    async with REIHE:
        t0 = time.time()
        text = await run_in_threadpool(engine.text, wav, 0 if genau else 1)
    return {"text": text, "rechenzeit": round(time.time() - t0, 2)}


@app.post("/api/transcribe")
async def transcribe(request: Request, audio: UploadFile = File(...)):
    global wartend
    if wartend >= MAX_WARTEND:
        return JSONResponse({"fehler": "Gerade sind viele Leute dran. Versuch es in einer Minute nochmals."},
                            status_code=503)
    data = await audio.read()
    if not data:
        raise HTTPException(400, "Leere Datei")
    if len(data) > 200 * 1024 * 1024:
        raise HTTPException(413, "Datei zu gross (max. 200 MB)")
    try:
        wav = await run_in_threadpool(read_audio, data, args.max_sec)  # Umwandeln blockiert sonst den Server
    except Exception as e:
        return JSONResponse({"fehler": f"Diese Datei kann ich nicht lesen ({type(e).__name__})."}, status_code=415)
    dauer = len(wav) / SR
    gekuerzt = dauer > args.max_sec
    if gekuerzt:
        wav = wav[: args.max_sec * SR]
    if len(wav) < 0.3 * SR:
        return JSONResponse({"fehler": "Die Aufnahme ist zu kurz."}, status_code=400)

    async def stream():
        global wartend
        def line(obj):
            return json.dumps(obj, ensure_ascii=False) + "\n"
        yield line({"typ": "start", "dauer": round(len(wav) / SR, 2), "gekuerzt": gekuerzt,
                    "max_sec": args.max_sec, "warten": REIHE.locked()})
        wartend += 1
        in_reihe = True
        try:
            async with REIHE:  # warten, ohne einen Server-Thread zu blockieren
                wartend -= 1
                in_reihe = False
                if await request.is_disconnected():  # Seite wurde inzwischen geschlossen
                    return
                t0 = time.time()
                saetze = engine.transcribe(wav)
                try:
                    async for seg in iterate_in_threadpool(saetze):
                        yield line({"typ": "satz", **seg})
                except Exception as e:  # Fehler im Modell: der Seite Bescheid geben statt abzubrechen
                    yield line({"typ": "fehler", "text": f"Fehler beim Abschreiben: {e}"})
                    return
                finally:  # Seite mittendrin geschlossen: Modell sofort freigeben, sonst hängt die nächste Aufnahme
                    saetze.close()
                sek = time.time() - t0
                yield line({"typ": "fertig", "rechenzeit": round(sek, 2),
                            "faktor": round(sek / max(len(wav) / SR, 0.1), 2)})
        finally:
            if in_reihe:  # abgebrochen, während noch gewartet wurde
                wartend -= 1

    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.post("/api/korrektur")
async def korrektur(audio: UploadFile = File(...), text: str = Form(...)):
    """Von Hand korrigierter Text + Audio -> data/korrekturen (gleiches Format wie die Aufnahme-App).
    Mit train.py --eigene data/korrekturen/metadata.tsv kommt es ins nächste Training."""
    if not SAMMELN:
        raise HTTPException(404, "Sammeln ist ausgeschaltet")
    text = " ".join(text.split())
    if not 2 <= len(text) <= 500:
        raise HTTPException(400, "Text fehlt oder ist zu lang")
    try:
        wav = await run_in_threadpool(read_audio, await audio.read(), 31)
    except Exception:
        raise HTTPException(415, "Audio nicht lesbar")
    dauer = len(wav) / SR
    if not 0.5 <= dauer <= 30:
        return JSONResponse({"fehler": "Fürs Training gehen nur Aufnahmen bis 30 Sekunden."}, status_code=400)
    import soundfile as sf
    (KORREKTUREN / "wav").mkdir(parents=True, exist_ok=True)
    meta = KORREKTUREN / "metadata.tsv"
    neu_datei = not meta.exists()
    n = 1 if neu_datei else sum(1 for _ in open(meta, encoding="utf-8"))
    satz_id = f"k{n:04d}"   # wie in der Aufnahme-App: jede 5. Nummer ist ein Testsatz
    datei = f"wav/app_{satz_id}.wav"
    sf.write(KORREKTUREN / datei, wav, SR)
    with open(meta, "a", encoding="utf-8") as f:
        if neu_datei:
            f.write("datei\tsprecher\tkanton\tort\tsatz_id\ttext\tdauer_s\tteil\tzeit\n")
        f.write(f"{datei}\tapp\t\t\t{satz_id}\t{text}\t{dauer:.2f}\ttrain\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
    print(f"Korrektur gespeichert: {satz_id} ({dauer:.1f} s) {text[:60]}", flush=True)
    return {"ok": True, "id": satz_id, "anzahl": n}


# ---------------------------------------------------------------- Start
def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def self_signed_cert():
    """Erzeugt einmalig ein eigenes HTTPS-Zertifikat (der Browser warnt, das ist bei eigenen Zertifikaten normal)."""
    d = HIER / ".zertifikat"
    d.mkdir(exist_ok=True)
    key, crt = d / "key.pem", d / "cert.pem"
    if not crt.exists():
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
                        "-keyout", str(key), "-out", str(crt), "-subj", f"/CN={CFG['name']}"],
                       check=True, capture_output=True)
    return str(key), str(crt)


if __name__ == "__main__":
    ssl = {}
    host = args.host
    if args.handy:
        host = "0.0.0.0"
        try:
            k, c = self_signed_cert()
            ssl = {"ssl_keyfile": k, "ssl_certfile": c}
        except Exception as e:
            print(f"HTTPS-Zertifikat ging nicht ({e}). Auf dem Handy geht dann nur 'Datei hochladen'.")
    schema = "https" if ssl else "http"
    print("\n" + "=" * 60)
    print(f"  {CFG['name']} läuft:  {schema}://localhost:{args.port}")
    if args.handy:
        print(f"  Auf dem Handy (gleiches WLAN):  {schema}://{lan_ip()}:{args.port}")
        print("  Warnung 'nicht sicher' -> 'Details' / 'Trotzdem öffnen' (eigenes Zertifikat)")
    print("  Beenden: Ctrl+C")
    print("=" * 60 + "\n", flush=True)
    uvicorn.run(app, host=host, port=args.port, log_level="warning", **ssl)
