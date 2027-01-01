"""Seite mitten im Abschreiben geschlossen: Das Modell muss für die nächste Aufnahme frei sein.

Läuft ohne Modell:  python -m pytest tests   (braucht app/requirements.txt und pytest)
"""
import asyncio
import gc
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
from fastapi import UploadFile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))


def test_modell_frei_nach_abbruch(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["server.py", "--model", "demo"])
    import server

    wav = io.BytesIO()
    sf.write(wav, np.zeros(server.SR, np.float32), server.SR, format="WAV")
    wav.seek(0)

    async def abbrechen():
        geschlossen = asyncio.Event()

        async def verbunden():
            return False

        async def receive():
            await geschlossen.wait()
            return {"type": "http.disconnect"}

        async def send(nachricht):
            if b'"satz"' in nachricht.get("body", b""):  # nach dem ersten Satz schliesst der Browser die Seite
                geschlossen.set()

        antwort = await server.transcribe(SimpleNamespace(is_disconnected=verbunden), UploadFile(wav))
        await antwort({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send)
        assert geschlossen.is_set()

    gc.disable()  # sonst räumt Python das Modell je nach Zeitpunkt zufällig doch noch frei
    try:
        asyncio.run(abbrechen())
        assert not server.engine.lock.locked()
    finally:
        gc.enable()
